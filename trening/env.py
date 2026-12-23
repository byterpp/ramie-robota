"""Thousands of arms at once on the graphics card, each with its own toys, accidents and helpful hands."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from . import scene
from .observe import ACT, apply_action, half_width, observe, quat_to_mat

wp.config.quiet = True

BATCHED = ("geom_size", "geom_rbound", "geom_aabb", "geom_friction", "body_mass", "body_subtreemass", "body_inertia", "body_invweight0", "dof_invweight0")
FINGERS = 9  # seven joints and two fingers come first in qpos and qvel
ARM_BODIES = ("link4", "link6", "hand")  # where a push can land
CALM_SPEED = 0.6  # radians a second; faster joints cost. Without it the arm put away eight toys in 13 s and nobody could join in


@wp.kernel
def outside_forces(
    qpos: wp.array2d[float], qvel: wp.array2d[float], mass: wp.array2d[float], inertia: wp.array2d[wp.vec3],
    toy: wp.array[int], body: wp.array[int], on: wp.array[int], at: wp.array[wp.vec3], cap: wp.array[float],
    push_body: wp.array[int], push: wp.array[wp.vec3], out: wp.array2d[wp.spatial_vector],
):  # fmt: skip
    """The hand and the push on one arm. Runs before every step of physics: a hand this firm, computed only once a
    decision, made light toys tremble, and the arm could not take them."""
    w = wp.tid()
    for k in range(out.shape[1]):
        out[w, k] = wp.spatial_vector()
    if on[w] != 0:
        b = body[w]
        q = FINGERS + 7 * toy[w]
        v = FINGERS + 6 * toy[w]
        m = mass[w, b]
        here = wp.vec3(qpos[w, q], qpos[w, q + 1], qpos[w, q + 2])
        speed = wp.vec3(qvel[w, v], qvel[w, v + 1], qvel[w, v + 2])
        force = scene.HAND_STIFFNESS * (at[w] - here) - 2.0 * wp.sqrt(scene.HAND_STIFFNESS * m) * speed + wp.vec3(0.0, 0.0, 9.81 * m)
        force = force * wp.min(1.0, cap[w] / wp.max(wp.length(force), 1e-6))
        # Fingers around a toy resist turning as well.
        turn = wp.quat(qpos[w, q + 4], qpos[w, q + 5], qpos[w, q + 6], qpos[w, q + 3])
        spin = wp.quat_rotate(turn, wp.vec3(qvel[w, v + 3], qvel[w, v + 4], qvel[w, v + 5]))
        size = (inertia[w, b][0] + inertia[w, b][1] + inertia[w, b][2]) / 3.0
        torque = -0.2 * size / scene.DT * spin
        torque = torque * wp.min(1.0, 0.1 / wp.max(wp.length(torque), 1e-9))
        out[w, b] = wp.spatial_vector(force, torque)
    out[w, push_body[w]] += wp.spatial_vector(push[w], wp.vec3(0.0, 0.0, 0.0))


@dataclass
class Settings:
    worlds: int = 8192
    seconds: float = 10.0  # an attempt ends after this time
    trouble: float = 1.0  # 0 no disturbances, 1 all of them; raised during training
    noise: float = 0.003  # metres, error of the seen position of the toy
    seed: int = 0


class GraspEnv:
    """Task: grasp the chosen toy, wherever it is, and carry it to the goal, whatever happens on the way.

    A toy may lie on the table or be held in the air by an invisible hand, which lets go once the robot
    has a grip. While the robot works, the hand may snatch the toy, and pushes may hit the arm.
    """

    def __init__(self, settings: Settings, device: str = "cuda:0"):
        self.cfg = settings
        self.device = torch.device(device)
        self.n = n = settings.worlds
        self.dt = scene.DT * scene.SUBSTEPS
        self.gen = torch.Generator(device=self.device).manual_seed(settings.seed)

        host = mujoco.MjModel.from_xml_string(scene.build())
        self.toys = [host.body(f"toy{i}").id for i in range(3)]
        self.toy_geoms = [host.geom(f"toy{i}").id for i in range(3)]
        self.arm = torch.tensor([host.body(b).id for b in ARM_BODIES], device=self.device)
        site = host.site("gripper").id
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(host, batch_sizes={name: n for name in BATCHED})
            self.m.opt.warn_overflow = False
            self.d = mjw.make_data(host, nworld=n, nconmax=40, njmax=150)
            # What the hand and the push do in the coming decision; the simulation reads it before every step.
            self.now = {
                "toy": wp.zeros(n, dtype=int), "body": wp.zeros(n, dtype=int), "on": wp.zeros(n, dtype=int), "at": wp.zeros(n, dtype=wp.vec3),
                "cap": wp.zeros(n, dtype=float), "push_body": wp.zeros(n, dtype=int), "push": wp.zeros(n, dtype=wp.vec3),
            }  # fmt: skip
            inputs = [self.d.qpos, self.d.qvel, self.m.body_mass, self.m.body_inertia, *self.now.values(), self.d.xfrc_applied]
            with wp.ScopedCapture() as capture:
                for _ in range(scene.SUBSTEPS):
                    wp.launch(outside_forces, dim=n, inputs=inputs)
                    mjw.step(self.m, self.d)
            self.graph = capture.graph
            with wp.ScopedCapture() as capture:
                mjw.forward(self.m, self.d)
            self.refresh = capture.graph

        view = wp.to_torch
        self.qpos, self.qvel, self.ctrl = view(self.d.qpos), view(self.d.qvel), view(self.d.ctrl)
        self.force = view(self.d.xfrc_applied)  # (n, body, 6): force, torque
        self.xpos = view(self.d.xpos)
        self.grip_pos = view(self.d.site_xpos)[:, site]
        self.grip_quat = view(self.d.site_xquat)[:, site]
        self.warm = view(self.d.qacc_warmstart)
        self.overflow = view(self.d.overflow)
        self.fields = {name: view(getattr(self.m, name)) for name in BATCHED}

        z = lambda *s, dtype=torch.float32: torch.zeros(n, *s, device=self.device, dtype=dtype)  # noqa: E731
        self.low = torch.tensor(scene.CTRL_LOW, device=self.device)
        self.high = torch.tensor(scene.CTRL_HIGH, device=self.device)
        self.home = torch.tensor(scene.HOME, device=self.device)
        self.geom_of = torch.tensor(self.toy_geoms, device=self.device)
        self.body_of = torch.tensor(self.toys, device=self.device)
        self.orders = {name: view(array) for name, array in self.now.items()}
        self.last_to_goal = z()
        self.half = z(3, 3)  # half extents of the three toys
        self.target = z(dtype=torch.long)  # which toy is wanted: also its shape
        self.goal = z(3)
        self.last_action = z(ACT)
        self.age = z(dtype=torch.long)
        self.held = z()  # seconds of a continuous grip
        self.there = z()  # seconds at the goal
        self.hand_on = z(dtype=torch.bool)  # is the invisible hand holding the toy
        self.hand_pos, self.hand_vel = z(3), z(3)
        self.hand_left = z()  # seconds until it lets go by itself
        self.hand_cap = z()  # newtons it can pull with
        self.push_left, self.push_body, self.push_force = z(), z(dtype=torch.long), z(3)
        self.rows = torch.arange(n, device=self.device)
        self.max_age = int(settings.seconds / self.dt)
        self.stats: dict[str, float] = {}
        self.reset(torch.ones(n, dtype=torch.bool, device=self.device))
        self.settle()
        self.age = torch.randint(0, self.max_age, (n,), generator=self.gen, device=self.device)

    @property
    def grip_rot(self) -> torch.Tensor:
        return quat_to_mat(self.grip_quat)

    # ---------- random numbers ----------

    def uniform(self, low, high, *shape) -> torch.Tensor:
        return torch.rand(self.n, *shape, generator=self.gen, device=self.device) * (high - low) + low

    def chance(self, p: float) -> torch.Tensor:
        return torch.rand(self.n, generator=self.gen, device=self.device) < p

    def random_quat(self) -> torch.Tensor:
        q = torch.randn(self.n, 4, generator=self.gen, device=self.device)
        return q / q.norm(dim=1, keepdim=True)

    # ---------- starting over ----------

    def reset(self, mask: torch.Tensor) -> None:
        """New arm pose, new toys and a new wish in the chosen worlds."""
        pose = self.home.repeat(self.n, 1)
        pose[:, :7] += self.uniform(-0.25, 0.25, 7)
        pose[:, 7:9] = self.uniform(0.0, 0.04, 1)
        self.qpos[:, :FINGERS] = torch.where(mask[:, None], pose, self.qpos[:, :FINGERS])
        self.qvel[:] = torch.where(mask[:, None], 0.0, self.qvel)
        self.warm[:] = torch.where(mask[:, None], 0.0, self.warm)
        self.ctrl[:] = torch.where(mask[:, None], pose[:, :8], self.ctrl)
        self.force[:] = torch.where(mask[:, None, None], 0.0, self.force)
        self.last_action = torch.where(mask[:, None], 0.0, self.last_action)
        self.age = torch.where(mask, 0, self.age)
        self.push_left = torch.where(mask, 0.0, self.push_left)
        self.new_toys(mask)
        for i in range(3):
            self.lay(mask, i)
        self.new_wish(mask)

    def settle(self) -> None:
        """Recomputes positions after a reset from outside, and remembers which toy each world began with."""
        wp.capture_launch(self.refresh)
        self.last_to_goal = (self.toy_state()[0] - self.goal).norm(dim=1)
        self.first_target = self.target.clone()

    def new_toys(self, mask: torch.Tensor) -> None:
        """Sizes, masses and friction. At least one side always fits between the fingers (8 cm)."""
        box = self.uniform(0.014, 0.032, 3)
        long = self.uniform(0.02, 0.06, 1)
        box = torch.where(self.chance(0.5)[:, None], torch.cat([box[:, :2], long], 1), box)
        r, h = self.uniform(0.014, 0.032, 1), self.uniform(0.018, 0.06, 1)
        ball = self.uniform(0.018, 0.034, 1)
        half = torch.stack([box, torch.cat([r, r, h], 1), ball.repeat(1, 3)], 1)
        size = torch.stack([box, torch.cat([r, h, h * 0], 1), torch.cat([ball, ball * 0, ball * 0], 1)], 1)
        mass = self.uniform(0.04, 0.35, 3)
        a, b, c = (half**2).unbind(-1)
        inertia = torch.stack([b + c, a + c, a + b], -1) / 3 * mass[..., None]
        inertia[:, 1, :2] = (mass[:, 1:2] / 12) * (3 * r**2 + 4 * h**2)
        inertia[:, 1, 2:] = mass[:, 1:2] / 2 * r**2
        inertia[:, 2] = 0.4 * mass[:, 2:3] * ball**2
        reach = torch.stack([box.norm(dim=1), torch.hypot(r, h)[:, 0], ball[:, 0]], 1)
        slide = self.uniform(0.5, 1.2, 3)

        self.half = torch.where(mask[:, None, None], half, self.half)
        for i, (body, geom) in enumerate(zip(self.toys, self.toy_geoms, strict=True)):
            dof = FINGERS + 6 * i
            for name, index, value in (
                ("geom_size", geom, size[:, i]),
                ("geom_rbound", geom, reach[:, i]),
                ("body_mass", body, mass[:, i]),
                ("body_subtreemass", body, mass[:, i]),  # the centre of mass is computed with this one
                ("body_inertia", body, inertia[:, i]),
                ("body_invweight0", body, torch.stack([1 / mass[:, i], (1 / inertia[:, i]).mean(1)], 1)),
            ):
                field = self.fields[name][:, index]
                field[:] = torch.where(mask.view(-1, *[1] * (field.dim() - 1)), value, field)
            aabb = self.fields["geom_aabb"][:, geom, 1]
            aabb[:] = torch.where(mask[:, None], half[:, i], aabb)
            friction = self.fields["geom_friction"][:, geom, 0]
            friction[:] = torch.where(mask, slide[:, i], friction)
            weight = self.fields["dof_invweight0"]
            weight[:, dof : dof + 3] = torch.where(mask[:, None], 1 / mass[:, i : i + 1], weight[:, dof : dof + 3])
            weight[:, dof + 3 : dof + 6] = torch.where(mask[:, None], (1 / inertia[:, i]).mean(1, keepdim=True), weight[:, dof + 3 : dof + 6])

    def spot(self) -> torch.Tensor:
        """A random place on the table within reach and outside the toy box."""
        return torch.cat([self.uniform(0.28, 0.68, 1), self.uniform(-0.28, 0.4, 1)], 1)

    def lay(self, mask: torch.Tensor, i: int) -> None:
        """Drops toy number i on the table from a small height; now and then puts it far away, out of the picture."""
        at = FINGERS + 7 * i
        quat = self.random_quat()
        flat = torch.zeros_like(quat)
        angle = self.uniform(0, math.pi)
        flat[:, 0], flat[:, 3] = angle.cos(), angle.sin()
        quat = torch.where(self.chance(0.6)[:, None], flat, quat)
        z = self.fields["geom_rbound"][:, self.toy_geoms[i]] + self.uniform(0.0, 0.06)
        place = torch.cat([self.spot(), z[:, None], quat], 1)
        place[:, 0] = torch.where(self.chance(0.35), 1.2 + 0.2 * i, place[:, 0])
        self.qpos[:, at : at + 7] = torch.where(mask[:, None], place, self.qpos[:, at : at + 7])
        dof = FINGERS + 6 * i
        self.qvel[:, dof : dof + 6] = torch.where(mask[:, None], 0.0, self.qvel[:, dof : dof + 6])

    def new_wish(self, mask: torch.Tensor) -> None:
        """Chooses a toy and where to take it. Almost half of them are offered in the air by a hand."""
        self.target = torch.where(mask, torch.randint(0, 3, (self.n,), generator=self.gen, device=self.device), self.target)
        at = FINGERS + 7 * self.target
        pos = self.qpos[self.rows[:, None], at[:, None] + torch.arange(3, device=self.device)]
        # The wanted toy has to be within reach.
        far = mask & ((pos[:, 0] > 0.75) | (pos[:, :2].norm(dim=1) > 0.8) | (pos[:, 0] < 0.2))
        reach = self.fields["geom_rbound"][self.rows, self.geom_of[self.target]]
        fresh = torch.cat([self.spot(), reach[:, None] + 0.03], 1)
        # From the very beginning: an arm that has only known toys on the table counts on it to stop the hand,
        # and dives past a toy held higher.
        air = mask & self.chance(0.3 + 0.2 * self.cfg.trouble)
        offered = torch.cat([self.uniform(0.32, 0.62, 1), self.uniform(-0.32, 0.38, 1), self.uniform(0.1, 0.42, 1)], 1)
        pos = torch.where(far[:, None], fresh, pos)
        pos = torch.where(air[:, None], offered, pos)
        self.move_toy(far | air, pos)
        quat = self.random_quat()
        q_at = at[:, None] + torch.arange(3, 7, device=self.device)
        self.qpos[self.rows[:, None], q_at] = torch.where(air[:, None], quat, self.qpos[self.rows[:, None], q_at])

        self.hand_on = torch.where(mask, air, self.hand_on)
        self.hand_pos = torch.where(mask[:, None], pos, self.hand_pos)
        drift = torch.randn(self.n, 3, generator=self.gen, device=self.device) * 0.05
        self.hand_vel = torch.where(mask[:, None], drift, self.hand_vel)
        self.hand_left = torch.where(mask, 60.0, self.hand_left)
        self.hand_cap = torch.where(mask, self.uniform(5.0, 20.0), self.hand_cap)

        over_bin = torch.tensor([*scene.BIN, 0.0], device=self.device) + self.uniform(-0.05, 0.05, 3)
        over_bin[:, 2] = self.uniform(0.24, 0.42)
        anywhere = torch.cat([self.uniform(0.3, 0.65, 1), self.uniform(-0.35, 0.4, 1), self.uniform(0.12, 0.55, 1)], 1)
        goal = torch.where(self.chance(0.5)[:, None], over_bin, anywhere)
        self.goal = torch.where(mask[:, None], goal, self.goal)
        self.held = torch.where(mask, 0.0, self.held)
        self.there = torch.where(mask, 0.0, self.there)

    def move_toy(self, mask: torch.Tensor, pos: torch.Tensor) -> None:
        """Puts the wanted toy somewhere else at once, at rest."""
        rows = self.rows[:, None]
        at = FINGERS + 7 * self.target[:, None] + torch.arange(3, device=self.device)
        dof = FINGERS + 6 * self.target[:, None] + torch.arange(6, device=self.device)
        self.qpos[rows, at] = torch.where(mask[:, None], pos, self.qpos[rows, at])
        self.qvel[rows, dof] = torch.where(mask[:, None], 0.0, self.qvel[rows, dof])

    # ---------- the wanted toy ----------

    def toy_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Position, orientation, velocity and spin (all in the world frame) of the wanted toy."""
        rows = self.rows[:, None]
        q = self.qpos[rows, FINGERS + 7 * self.target[:, None] + torch.arange(7, device=self.device)]
        v = self.qvel[rows, FINGERS + 6 * self.target[:, None] + torch.arange(6, device=self.device)]
        rot = quat_to_mat(q[:, 3:])
        return q[:, :3], rot, v[:, :3], (rot @ v[:, 3:, None])[..., 0]  # MuJoCo keeps the spin in the frame of the body

    def grasped(self) -> torch.Tensor:
        """The toy sits between the fingers and keeps them apart, by just as much as it is wide.

        Checking only that the fingers cannot close is not enough: the arm learned to jam them against
        the table next to the toy and collect the reward for nothing.
        """
        pos, rot, _, _ = self.toy_state()
        grip = self.grip_rot
        local = (grip.transpose(1, 2) @ (pos - self.grip_pos)[..., None])[..., 0]
        width = half_width(rot, self.half[self.rows, self.target], self.target, grip[:, :, 1])
        reach = self.half[self.rows, self.target].norm(dim=1)
        finger = self.qpos[:, 7]
        centred = (local[:, 1].abs() < 0.008) & (local[:, 0].abs() < 0.012 + 0.6 * reach) & (local[:, 2].abs() < 0.012 + 0.6 * reach)
        return centred & (finger < width + 0.0025) & (finger > 0.4 * width) & (finger - self.ctrl[:, 7] > 0.003)

    def observation(self) -> torch.Tensor:
        pos, rot, vel, spin = self.toy_state()
        seen = pos + torch.randn(self.n, 3, generator=self.gen, device=self.device) * self.cfg.noise
        half = self.half[self.rows, self.target]
        return observe(self.qpos[:, :8], self.qvel[:, :8], self.ctrl, self.last_action, self.grip_pos, self.grip_rot, seen, rot, vel, spin, half, self.target, self.goal)

    # ---------- hands and accidents ----------

    def disturb(self, toy_pos: torch.Tensor, grip: torch.Tensor) -> None:
        level = self.cfg.trouble
        # A hand grabs the toy and pulls it to another place, also out of the gripper.
        snatch = ~self.hand_on & self.chance(0.25 * self.dt * level)
        away = toy_pos + torch.randn(self.n, 3, generator=self.gen, device=self.device) * torch.tensor([0.12, 0.16, 0.08], device=self.device)
        away[:, 2] = away[:, 2].clamp(0.05, 0.5)
        away[:, 0] = away[:, 0].clamp(0.3, 0.68)
        away[:, 1] = away[:, 1].clamp(-0.4, 0.42)
        self.hand_on |= snatch
        s = snatch[:, None]
        self.hand_pos = torch.where(s, toy_pos, self.hand_pos)
        left = self.uniform(0.4, 1.4)
        self.hand_vel = torch.where(s, (away - toy_pos) / left[:, None].clamp_max(0.7), self.hand_vel)
        self.hand_left = torch.where(snatch, left, self.hand_left)
        self.hand_cap = torch.where(snatch, self.uniform(3.0, 20.0), self.hand_cap)

        # The hand is a soft spring with a limited force; it gives up when its time is over or the robot holds on.
        self.hand_left = self.hand_left - self.dt
        self.hand_pos = self.hand_pos + self.hand_vel * self.dt
        sway = torch.randn(self.n, 3, generator=self.gen, device=self.device) * 0.08
        self.hand_vel = torch.where((self.hand_left > 50)[:, None] & self.chance(0.02)[:, None], sway, self.hand_vel)
        self.hand_pos[:, 0].clamp_(0.3, 0.68)
        self.hand_pos[:, 1].clamp_(-0.4, 0.42)
        self.hand_pos[:, 2].clamp_(0.05, 0.45)
        gives = (self.hand_left > 50) & grip & (self.held > 0.25)
        self.hand_on &= (self.hand_left > 0) & ~gives
        # Pushes on the arm.
        hit = (self.push_left <= 0) & self.chance(0.35 * self.dt * level)
        self.push_left = torch.where(hit, self.uniform(0.08, 0.4), self.push_left - self.dt)
        self.push_body = torch.where(hit, self.arm[torch.randint(0, len(self.arm), (self.n,), generator=self.gen, device=self.device)], self.push_body)
        push = torch.randn(self.n, 3, generator=self.gen, device=self.device)
        push = push / push.norm(dim=1, keepdim=True) * self.uniform(10, 70, 1)
        self.push_force = torch.where(hit[:, None], push, self.push_force)

        values = {
            "toy": self.target, "body": self.body_of[self.target], "on": self.hand_on, "at": self.hand_pos, "cap": self.hand_cap,
            "push_body": self.push_body, "push": torch.where((self.push_left > 0)[:, None], self.push_force, 0.0),
        }  # fmt: skip
        for name, value in values.items():
            self.orders[name].copy_(value)

    # ---------- one decision ----------

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the next observation, reward, and whether the attempt ended (for good, by time)."""
        action = action.clamp(-1, 1)
        toy_pos, _, _, _ = self.toy_state()
        self.disturb(toy_pos, self.grasped())
        self.ctrl[:] = apply_action(action, self.qpos[:, :8], self.low, self.high)
        wp.capture_launch(self.graph)

        toy_pos, _, _, _ = self.toy_state()
        grip = self.grasped()
        self.held = torch.where(grip, self.held + self.dt, 0.0)
        distance = (toy_pos - self.grip_pos).norm(dim=1)
        to_goal = (toy_pos - self.goal).norm(dim=1)
        arrived = grip & (to_goal < 0.04)
        self.there = torch.where(arrived, self.there + self.dt, 0.0)
        success = self.there > 0.4

        # Three lessons from failed attempts. A delivery has to pay clearly more than holding a toy next to the
        # goal for ever, or the arm hovers there. Far from the goal there must be a slope to climb, or it never
        # lifts what it has caught: hence the wide and the narrow hill, the lift, and pay for every centimetre.
        carrying = grip.float() * (self.held > 0.06)
        # First learn, then learn to do it calmly: asked for both at once, the arm hardly dared to move.
        calm = min(1.0, 2 * self.cfg.trouble)
        lifted = ((toy_pos[:, 2] - self.fields["geom_rbound"][self.rows, self.geom_of[self.target]]) / 0.06).clamp(0, 1)
        progress = (self.last_to_goal - to_goal).clamp(-0.05, 0.05) * carrying
        self.last_to_goal = to_goal
        reward = (
            0.4 * (1 - torch.tanh(5 * distance))
            + 0.3 * (1 - torch.tanh(25 * distance))
            + 0.3 * carrying
            + 0.6 * carrying * lifted
            + 1.2 * carrying * (1 - torch.tanh(1.8 * to_goal))
            + 0.9 * carrying * (1 - torch.tanh(9 * to_goal))
            + 60.0 * progress
            - (0.02 + 0.03 * calm) * (action - self.last_action).square().sum(1)
            - 0.01 * action[:, :7].square().sum(1)
            - 0.004 * self.qvel[:, :7].square().sum(1)
            - 3.0 * calm * (self.qvel[:, :7].abs() - CALM_SPEED).clamp_min(0).square().sum(1)
            - 0.05 * (self.qpos[:, [0, 2, 4]] - self.home[[0, 2, 4]]).square().sum(1)
            - 2.0 * (0.012 - self.grip_pos[:, 2]).clamp_min(0) / 0.012
        ) * 0.1  # fmt: skip
        reward = reward + 30.0 * success

        self.last_action = action
        self.age += 1
        bad = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1) | (self.qvel[:, :7].abs() > 40).any(1)
        lost = (toy_pos[:, :2].norm(dim=1) > 0.9) | (toy_pos[:, 0] < 0.1) | (toy_pos[:, 2] < -0.05)
        in_bin = ~grip & (toy_pos[:, 2] < scene.BIN_HEIGHT) & ((toy_pos[:, :2] - torch.tensor(scene.BIN, device=self.device)).abs() < scene.BIN_HALF).all(1)
        # A toy that rolled away or fell into the box cannot be reached: another wish, the attempt goes on.
        rewish = success | ((lost | in_bin) & ~bad)
        timeout = self.age >= self.max_age
        reward = torch.where(bad, torch.zeros_like(reward), reward)
        self.success, self.lost = success, lost | in_bin
        self.count(success, grip, self.lost, bad)

        done = bad | timeout
        if rewish.any():
            again = rewish & ~done
            for i in range(3):
                self.lay(again & (self.target == i), i)
            self.new_wish(again)
        if done.any():
            self.reset(done)
        if (rewish | done).any():
            wp.capture_launch(self.refresh)
            fresh = (self.toy_state()[0] - self.goal).norm(dim=1)
            self.last_to_goal = torch.where(rewish | done, fresh, self.last_to_goal)
        return self.observation(), reward, bad, timeout & ~bad

    def count(self, success, grip, lost, bad) -> None:
        now = {"success": success, "grip": grip, "lost": lost, "bad": bad}
        for key, value in now.items():
            self.stats[key] = self.stats.get(key, 0) + value.float().mean()
        self.stats["steps"] = self.stats.get("steps", 0) + 1

    def report(self) -> dict[str, float]:
        """Averages since the last call: toys delivered per minute, share of time with a grip, losses per minute."""
        s, self.stats = self.stats, {}
        minutes = s["steps"] * self.dt / 60
        return {"per_minute": float(s["success"]) / minutes, "grip": float(s["grip"]) / s["steps"], "lost": float(s["lost"]) / minutes, "bad": float(s["bad"]) / minutes}
