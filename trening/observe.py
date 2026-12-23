"""What the network is told about the world. src/brain/observe.js does exactly the same for the browser.

Everything about the toy is given in the frame of the gripper, and its orientation in a form that does
not change when a symmetric shape is turned onto itself: a cube rotated by 90 degrees is the same cube,
so the network should not have to learn that six times over.
"""

from __future__ import annotations

import torch

from .scene import CTRL_HIGH, HOME

OBS = 67
ACT = 8
LEAD = 0.1  # radians by which a motor target may lead its joint: the full strength of one action

# Order of the object's axes along the x, y and z axes of the gripper.
_PERMUTATIONS = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) from unit quaternions (w, x, y, z)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).unflatten(-1, (3, 3))  # fmt: skip


def canonical(rot: torch.Tensor, half: torch.Tensor, shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orientation of a toy in the gripper frame, freed from the symmetries of its shape.

    rot: (n, 3, 3), axes of the toy in columns. half: (n, 3), half extents along these axes
    (cylinder: r, r, h; sphere: r, r, r). shape: (n,), 0 box, 1 cylinder, 2 sphere.
    Returns columns (n, 3, 3), each as close to the gripper axis of the same number as the shape
    allows, and the half extents along them.
    """
    n = rot.shape[0]
    rows = torch.arange(n, device=rot.device)

    # Box: match its axes to the gripper axes in the best of six orders, and flip them to agree.
    perm = _PERMUTATIONS.to(rot.device)
    score = sum(rot[:, i, :].abs()[:, perm[:, i]] for i in range(3))
    order = perm[score.argmax(1)]
    axes = torch.stack([rot[rows, :, order[:, i]] for i in range(3)], -1)
    sign = torch.where(torch.diagonal(axes, dim1=1, dim2=2) < 0, -1.0, 1.0)
    axes = axes * sign[:, None, :]
    sizes = torch.gather(half, 1, order)

    # Cylinder: only its own axis matters; the other two are the gripper axes straightened to be square to it.
    own = rot[:, :, 2]
    k = own.abs().argmax(1)
    own = own * torch.where(own[rows, k] < 0, -1.0, 1.0)[:, None]
    j = (k + 1) % 3
    unit = torch.eye(3, device=rot.device, dtype=rot.dtype)[j]
    b = unit - (unit * own).sum(1, keepdim=True) * own
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-6)
    c = torch.linalg.cross(own, b)
    tube = torch.zeros_like(rot)
    tube[rows, :, k] = own
    tube[rows, :, j] = b
    tube[rows, :, (k + 2) % 3] = c
    tube_sizes = half[:, :1].repeat(1, 3)
    tube_sizes[rows, k] = half[:, 2]

    is_tube = shape == 1
    is_ball = shape == 2
    axes = torch.where(is_tube[:, None, None], tube, axes)
    axes = torch.where(is_ball[:, None, None], torch.eye(3, device=rot.device, dtype=rot.dtype), axes)
    sizes = torch.where(is_tube[:, None], tube_sizes, sizes)
    return axes, sizes


def half_width(rot: torch.Tensor, half: torch.Tensor, shape: torch.Tensor, along: torch.Tensor) -> torch.Tensor:
    """Half of the width of a toy measured along a unit vector: how far apart it keeps two flat fingers."""
    part = (rot.transpose(1, 2) @ along[..., None])[..., 0].abs()
    box = (part * half).sum(1)
    tube = half[:, 0] * (1 - part[:, 2] ** 2).clamp_min(0).sqrt() + half[:, 2] * part[:, 2]
    return torch.where(shape == 0, box, torch.where(shape == 1, tube, half[:, 0]))


def observe(
    q: torch.Tensor, qd: torch.Tensor, ctrl: torch.Tensor, last_action: torch.Tensor,
    grip_pos: torch.Tensor, grip_rot: torch.Tensor,
    toy_pos: torch.Tensor, toy_rot: torch.Tensor, toy_vel: torch.Tensor, toy_spin: torch.Tensor,
    half: torch.Tensor, shape: torch.Tensor, goal: torch.Tensor,
) -> torch.Tensor:  # fmt: skip
    """Observation (n, OBS). q, qd: 8 values (seven joints and one finger); velocities in the world frame."""
    home = torch.tensor(HOME[:7], device=q.device, dtype=q.dtype)
    inv = grip_rot.transpose(1, 2)
    local = lambda v: (inv @ v.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    axes, sizes = canonical(inv @ toy_rot, half, shape)
    return torch.cat(
        [
            q[:, :7] - home,
            qd[:, :7] * 0.3,
            q[:, 7:8] * 25,
            (q[:, 7:8] - ctrl[:, 7:8]) * 50,
            (ctrl[:, :7] - q[:, :7]) * 10,
            grip_pos,
            grip_rot[:, :, 1],
            grip_rot[:, :, 2],
            local(toy_pos - grip_pos) * 4,
            axes[:, :, 1],
            axes[:, :, 2],
            sizes * 20,
            torch.nn.functional.one_hot(shape, 3).to(q.dtype),
            local(toy_vel),
            local(toy_spin) * 0.1,
            toy_pos,
            (goal - toy_pos) * 3,
            last_action,
        ],
        1,
    ).clamp(-8, 8)


def apply_action(action: torch.Tensor, q: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """New motor targets: each joint is pulled away from where it is now, the gripper goes where it is told.

    Targets do not add up over time. When they did, the arm pressed toys against the table with its motors
    at the limit, where a slightly different action changes nothing, and so it never found out how to lift.
    It also makes the arm soft: a person can push it aside.
    """
    joints = q[:, :7] + action[:, :7].clamp(-1, 1) * LEAD
    grip = (action[:, 7:8].clamp(-1, 1) + 1) * 0.5 * CTRL_HIGH[7]
    return torch.minimum(torch.maximum(torch.cat([joints, grip], 1), low), high)
