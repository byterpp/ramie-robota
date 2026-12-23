"""The simulated world. Needs an NVIDIA card; without one these tests are skipped."""

import mujoco
import numpy as np
import pytest
import torch

from trening import scene
from trening.env import FINGERS, GraspEnv, Settings
from trening.observe import half_width

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics card")


@pytest.fixture(scope="module")
def env():
    return GraspEnv(Settings(worlds=128, trouble=0.0, noise=0.0, seed=3))


def restart(env, trouble=0.0):
    env.cfg.trouble = trouble
    env.gen.manual_seed(7)
    env.reset(torch.ones(env.n, dtype=torch.bool, device=env.device))
    env.settle()
    env.age[:] = 0


def idle(env, steps):
    action = torch.zeros(env.n, 8, device=env.device)
    for _ in range(steps):
        env.step(action)


def test_the_scene_compiles_and_the_gripper_points_down():
    model = mujoco.MjModel.from_xml_string(scene.build())
    data = mujoco.MjData(model)
    data.qpos[:FINGERS] = scene.HOME
    mujoco.mj_forward(model, data)
    site = model.site("gripper").id
    assert model.nu == 8
    assert np.allclose(data.site_xmat[site].reshape(3, 3)[:, 2], [0, 0, -1], atol=1e-3)
    assert 0.3 < data.site_xpos[site][0] < 0.6


def test_random_sizes_and_weights_keep_the_world_stable(env):
    # Without the subtree mass set for each world, toys used to fly off at the speed of light.
    restart(env)
    env.overflow[:] = 0
    idle(env, 60)
    assert torch.isfinite(env.qpos).all()
    speed = env.qvel[:, FINGERS:].reshape(env.n, 3, 6)[..., :3].norm(dim=-1)
    assert speed.max() < 3
    assert speed.median() < 0.05


def test_toys_rest_on_the_table_at_the_height_of_their_size(env):
    restart(env)
    idle(env, 100)
    ball = env.qpos[:, FINGERS + 14 : FINGERS + 17]
    on_table = (ball[:, 2] < 0.05) & (env.target != 2)
    assert on_table.sum() > 20
    assert torch.allclose(ball[on_table, 2], env.half[on_table, 2, 0], atol=1.5e-3)


def test_same_motion_as_on_the_processor(env):
    """One world of the card against ordinary MuJoCo with a model compiled for the same toys."""
    restart(env)
    w = 5
    friction = env.fields["geom_friction"][w, :, 0].tolist()
    mass = env.fields["body_mass"][w].tolist()
    half = env.half[w].tolist()
    sizes = (tuple(half[0]), (half[1][0], half[1][2]), (half[2][0],))
    toys = tuple(scene.Toy(s, z, mass[env.toys[i]], friction[env.toy_geoms[i]]) for i, (s, z) in enumerate(zip(scene.SHAPES, sizes, strict=True)))
    model = mujoco.MjModel.from_xml_string(scene.build(toys))
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.ctrl[:] = env.qpos[w].cpu().numpy(), env.qvel[w].cpu().numpy(), env.ctrl[w].cpu().numpy()
    env.hand_on[:] = False
    gen = torch.Generator().manual_seed(1)
    for _ in range(40):
        action = torch.rand(8, generator=gen) * 2 - 1
        env.step(action.to(env.device).repeat(env.n, 1))
        data.ctrl[:] = env.ctrl[w].cpu().numpy()
        for _ in range(scene.SUBSTEPS):
            mujoco.mj_step(model, data)
    assert np.allclose(env.qpos[w, :7].cpu().numpy(), data.qpos[:7], atol=0.01)


def test_jammed_fingers_are_not_a_grasp(env):
    restart(env)
    # Toy exactly between the fingers, which are wide open but told to close.
    pos = env.grip_pos.clone()
    env.move_toy(torch.ones(env.n, dtype=torch.bool, device=env.device), pos)
    env.qpos[:, 7:9] = 0.04
    env.ctrl[:, 7] = 0.0
    _, rot, _, _ = env.toy_state()
    width = half_width(rot, env.half[env.rows, env.target], env.target, env.grip_rot[:, :, 1])
    fits = width < 0.035
    assert fits.sum() > 20
    assert not env.grasped()[fits].any()
    # Fingers closed on the toy are a grasp.
    env.qpos[:, 7:9] = width[:, None]
    assert env.grasped()[fits].all()


def test_an_offered_toy_hangs_in_the_air(env):
    restart(env, trouble=1.0)
    offered = env.hand_on.clone()
    assert 0.35 < offered.float().mean() < 0.65
    env.cfg.trouble = 0.0
    idle(env, 50)
    still = offered & env.hand_on
    pos, _, _, _ = env.toy_state()
    assert still.sum() > 20
    assert (pos - env.hand_pos)[still].norm(dim=1).median() < 0.02


def test_goals_are_within_reach_and_half_of_them_over_the_box(env):
    restart(env)
    assert env.goal[:, :2].norm(dim=1).max() < 0.8
    over = ((env.goal[:, :2] - torch.tensor(scene.BIN, device=env.device)).abs() < scene.BIN_HALF).all(1)
    assert 0.35 < over.float().mean() < 0.65
    assert env.goal[over, 2].min() > scene.BIN_HEIGHT + 0.1
