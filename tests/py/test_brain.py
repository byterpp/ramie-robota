"""Observations, learning rules: things that would fail silently."""

import math

import pytest
import torch

from trening.observe import ACT, LEAD, OBS, apply_action, canonical, half_width, observe, quat_to_mat
from trening.ppo import Brain, Normalizer, advantages
from trening.scene import CTRL_HIGH, CTRL_LOW, HOME


def quats(n, seed=0):
    q = torch.randn(n, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return q / q.norm(dim=1, keepdim=True)


def about(axis: int, angle: float) -> torch.Tensor:
    q = torch.zeros(1, 4, dtype=torch.float64)
    q[0, 0], q[0, 1 + axis] = math.cos(angle / 2), math.sin(angle / 2)
    return quat_to_mat(q)


def test_rotation_matrices():
    m = quat_to_mat(quats(50))
    assert torch.allclose(m @ m.transpose(1, 2), torch.eye(3, dtype=m.dtype).expand(50, 3, 3), atol=1e-12)
    assert torch.allclose(torch.linalg.det(m), torch.ones(50, dtype=m.dtype))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_box_turned_onto_itself_looks_the_same(axis):
    rot, half = quat_to_mat(quats(200)), torch.tensor([[0.02, 0.03, 0.05]], dtype=torch.float64).repeat(200, 1)
    box = torch.zeros(200, dtype=torch.long)
    before = canonical(rot, half, box)
    after = canonical(rot @ about(axis, math.pi), half, box)
    assert torch.allclose(before[0], after[0], atol=1e-9)
    assert torch.equal(before[1], after[1])


def test_a_cylinder_spun_about_its_axis_looks_the_same():
    rot, half = quat_to_mat(quats(200)), torch.tensor([[0.02, 0.02, 0.05]], dtype=torch.float64).repeat(200, 1)
    tube = torch.ones(200, dtype=torch.long)
    before, after = canonical(rot, half, tube), canonical(rot @ about(2, 1.234), half, tube)
    assert torch.allclose(before[0], after[0], atol=1e-9)
    assert torch.allclose(before[0].transpose(1, 2) @ before[0], torch.eye(3, dtype=rot.dtype).expand(200, 3, 3), atol=1e-9)


def test_width_between_two_fingers():
    along = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    half = torch.tensor([[0.02, 0.03, 0.05]], dtype=torch.float64)
    flat, turned = about(2, 0.0), about(2, math.pi / 2)
    width = lambda rot, shape, h=half: half_width(rot, h, torch.tensor([shape]), along).item()  # noqa: E731
    assert width(flat, 0) == pytest.approx(0.03)
    assert width(turned, 0) == pytest.approx(0.02)
    assert width(about(2, math.pi / 4), 0) == pytest.approx(0.05 / math.sqrt(2))
    tube = torch.tensor([[0.02, 0.02, 0.05]], dtype=torch.float64)
    assert width(flat, 1, tube) == pytest.approx(0.02), "standing"
    assert width(about(0, math.pi / 2), 1, tube) == pytest.approx(0.05), "lying along the fingers"
    assert width(turned, 2, tube * 0 + 0.03) == pytest.approx(0.03)


def test_observation_has_the_declared_size_and_no_wild_numbers():
    n = 30
    r = lambda *s: torch.randn(n, *s, dtype=torch.float64)  # noqa: E731
    rot = quat_to_mat(quats(n))
    obs = observe(r(8), r(8) * 100, r(8), r(8), r(3), rot, r(3), rot, r(3) * 50, r(3), r(3).abs(), torch.arange(n) % 3, r(3))
    assert obs.shape == (n, OBS)
    assert obs.abs().max() <= 8


def test_moving_everything_together_changes_only_absolute_positions():
    n = 20
    r = lambda *s: torch.randn(n, *s, dtype=torch.float64) * 0.2  # noqa: E731
    q, qd, ctrl, act, grip, toy, vel, spin, goal = r(8), r(8), r(8), r(8), r(3), r(3), r(3), r(3), r(3)
    rot, half, shape = quat_to_mat(quats(n)), r(3).abs(), torch.arange(n) % 3
    shift = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)
    a = observe(q, qd, ctrl, act, grip, rot, toy, rot, vel, spin, half, shape, goal)
    b = observe(q, qd, ctrl, act, grip + shift, rot, toy + shift, rot, vel, spin, half, shape, goal + shift)
    changed = (a - b).abs().max(0).values > 1e-9
    assert set(changed.nonzero().flatten().tolist()) == {*range(23, 26), *range(53, 56)}


def test_motor_targets_lead_the_joints_and_respect_limits():
    low, high = torch.tensor(CTRL_LOW), torch.tensor(CTRL_HIGH)
    q = torch.tensor([HOME[:8]])
    step = apply_action(torch.full((1, ACT), -5.0), q, low, high) - q
    assert torch.allclose(step[0, :7], torch.full((7,), -LEAD), atol=1e-6)
    ctrl = apply_action(torch.ones(1, ACT), high[None] - 0.01, low, high)
    assert torch.all(ctrl <= high)
    assert apply_action(torch.zeros(1, ACT), q, low, high)[0, 7].item() == pytest.approx(0.02), "gripper half open"


def test_advantages_against_the_definition():
    reward = torch.tensor([[1.0], [0.0], [2.0], [0.5]])
    value = torch.tensor([[0.3], [0.7], [0.1], [0.9]])
    no = torch.zeros(4, 1, dtype=torch.bool)
    adv, target = advantages(reward, value, torch.tensor([0.4]), no, no, 0.9, 0.8)
    delta = [1 + 0.9 * 0.7 - 0.3, 0 + 0.9 * 0.1 - 0.7, 2 + 0.9 * 0.9 - 0.1, 0.5 + 0.9 * 0.4 - 0.9]
    assert adv[0].item() == pytest.approx(sum(d * 0.72**i for i, d in enumerate(delta)))
    assert torch.allclose(target, adv + value)
    # After a failure nothing follows; after running out of time the expected future still counts.
    failed = no.clone()
    failed[1] = True
    assert advantages(reward, value, torch.tensor([0.4]), failed, no, 0.9, 0.8)[0][1].item() == pytest.approx(-0.7)
    assert advantages(reward, value, torch.tensor([0.4]), no, failed, 0.9, 0.8)[0][1].item() == pytest.approx(0.9 * 0.7 - 0.7)


def test_normaliser_matches_all_data_at_once():
    data = torch.randn(3000, 5, generator=torch.Generator().manual_seed(1)) * torch.arange(1, 6) + 7
    norm = Normalizer(5)
    for part in data.split(700):
        norm.update(part)
    assert torch.allclose(norm.mean, data.mean(0), atol=1e-2)
    assert torch.allclose(norm.var, data.var(0, unbiased=False), rtol=1e-2)


def test_a_new_brain_starts_gently():
    brain = Brain(OBS, ACT)
    assert brain.act(torch.randn(100, OBS)).abs().max() < 0.15
