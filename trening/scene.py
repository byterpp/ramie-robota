"""The physical scene, written as MJCF. The same text is simulated on the GPU during training and in the browser.

Masses, joints and motors of the arm come from the Franka Emika Panda model in MuJoCo Menagerie
(Apache 2.0). Collision shapes are simple boxes and capsules: they are fast, and the pads of the
fingers, which decide about a grasp, keep their real size.
"""

from __future__ import annotations

from dataclasses import dataclass

DT = 0.005  # one step of physics, seconds
SUBSTEPS = 4  # physics steps per decision of the network: 50 decisions a second

HOME = (0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785, 0.04, 0.04)
CTRL_LOW = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0)
CTRL_HIGH = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04)

# Middle of the toy box, half of its inner width, height and thickness of the walls.
BIN = (0.40, -0.50)
BIN_HALF = 0.13
BIN_HEIGHT = 0.11
BIN_WALL = 0.008

SHAPES = ("box", "cylinder", "sphere")

HAND_STIFFNESS = 400.0  # newtons per metre, of a hand that holds a toy


@dataclass(frozen=True)
class Toy:
    """A loose object: shape, half sizes (box: x, y, z; cylinder: radius, half height; sphere: radius), kilograms."""

    shape: str
    size: tuple[float, ...]
    mass: float = 0.12
    friction: float = 0.9


# In training every world has one toy of each shape; sizes, masses and friction are drawn anew all the time.
TRAINING_TOYS = (Toy("box", (0.025, 0.025, 0.025)), Toy("cylinder", (0.025, 0.04)), Toy("sphere", (0.028,)))

_LINKS = """
    <body name="link0" gravcomp="1">
      <geom type="cylinder" size="0.075 0.07" pos="-0.03 0 0.07" class="arm"/>
      <body name="link1" pos="0 0 0.333" gravcomp="1">
        <inertial mass="4.970684" pos="0.003875 0.002081 -0.04762" fullinertia="0.70337 0.70661 0.0091170 -0.00013900 0.0067720 0.019169"/>
        <joint name="joint1" damping="40"/>
        <body name="link2" quat="1 -1 0 0" gravcomp="1">
          <inertial mass="0.646926" pos="-0.003141 -0.02872 0.003495" fullinertia="0.0079620 2.8110e-2 2.5995e-2 -3.925e-3 1.0254e-2 7.04e-4"/>
          <joint name="joint2" range="-1.7628 1.7628" damping="40"/>
          <geom type="capsule" fromto="0 0 0 0 -0.27 0" size="0.058" class="arm"/>
          <body name="link3" pos="0 -0.316 0" quat="1 1 0 0" gravcomp="1">
            <joint name="joint3" damping="40"/>
            <inertial mass="3.228604" pos="2.7518e-2 3.9252e-2 -6.6502e-2" fullinertia="3.7242e-2 3.6155e-2 1.083e-2 -4.761e-3 -1.1396e-2 -1.2805e-2"/>
            <body name="link4" pos="0.0825 0 0" quat="1 1 0 0" gravcomp="1">
              <inertial mass="3.587895" pos="-5.317e-2 1.04419e-1 2.7454e-2" fullinertia="2.5853e-2 1.9552e-2 2.8323e-2 7.796e-3 -1.332e-3 8.641e-3"/>
              <joint name="joint4" range="-3.0718 -0.0698" damping="40"/>
              <geom type="capsule" fromto="-0.0825 0.06 0 -0.0825 0.3 0" size="0.058" class="arm"/>
              <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0" gravcomp="1">
                <inertial mass="1.225946" pos="-1.1953e-2 4.1065e-2 -3.8437e-2" fullinertia="3.5549e-2 2.9474e-2 8.627e-3 -2.117e-3 -4.037e-3 2.29e-4"/>
                <joint name="joint5" damping="2"/>
                <body name="link6" quat="1 1 0 0" gravcomp="1">
                  <inertial mass="1.666555" pos="6.0149e-2 -1.4117e-2 -1.0517e-2" fullinertia="1.964e-3 4.354e-3 5.433e-3 1.09e-4 -1.158e-3 3.41e-4"/>
                  <joint name="joint6" range="-0.0175 3.7525" damping="2"/>
                  <geom type="capsule" fromto="0.02 0 0 0.088 0 0" size="0.05" class="arm"/>
                  <body name="link7" pos="0.088 0 0" quat="1 1 0 0" gravcomp="1">
                    <inertial mass="7.35522e-01" pos="1.0517e-2 -4.252e-3 6.1597e-2" fullinertia="1.2516e-2 1.0027e-2 4.815e-3 -4.28e-4 -1.196e-3 -7.41e-4"/>
                    <joint name="joint7" damping="2"/>
                    <body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834" gravcomp="1">
                      <inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>
                      <geom name="palm" type="capsule" size="0.032 0.066" quat="1 1 0 0" pos="0 0 0.03" class="hand"/>
                      <site name="gripper" pos="0 0 0.1034"/>
                      <body name="left_finger" pos="0 0 0.0584" gravcomp="1">
                        <inertial mass="0.015" pos="0 0 0" diaginertia="2.375e-6 2.375e-6 7.5e-7"/>
                        <joint name="finger_joint1" class="finger" damping="10"/>
                        <geom type="box" size="0.0105 0.0105 0.027" pos="0 0.0145 0.027" class="hand"/>
                        <geom name="left_pad" type="box" size="0.009 0.0058 0.0095" pos="0 0.0058 0.0447" class="hand"/>
                      </body>
                      <body name="right_finger" pos="0 0 0.0584" quat="0 0 0 1" gravcomp="1">
                        <inertial mass="0.015" pos="0 0 0" diaginertia="2.375e-6 2.375e-6 7.5e-7"/>
                        <joint name="finger_joint2" class="finger" damping="10"/>
                        <geom type="box" size="0.0105 0.0105 0.027" pos="0 0.0145 0.027" class="hand"/>
                        <geom name="right_pad" type="box" size="0.009 0.0058 0.0095" pos="0 0.0058 0.0447" class="hand"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def _bin() -> str:
    x, y, h, w, t = *BIN, BIN_HALF, BIN_HEIGHT / 2, BIN_WALL / 2
    side = h + 2 * t
    walls = [
        (x, y, t, h, h, t),
        (x - h - t, y, w, t, side, w),
        (x + h + t, y, w, t, side, w),
        (x, y - h - t, w, side, t, w),
        (x, y + h + t, w, side, t, w),
    ]
    return "\n".join(
        f'    <geom type="box" pos="{a:.4f} {b:.4f} {c:.4f}" size="{d:.4f} {e:.4f} {f:.4f}" class="table"/>' for a, b, c, d, e, f in walls
    )


def _toy(i: int, toy: Toy) -> str:
    size = " ".join(f"{s:.4f}" for s in toy.size)
    x, y = 0.45 + 0.12 * (i % 3), -0.1 + 0.14 * (i // 3)
    return (
        f'    <body name="toy{i}" pos="{x:.3f} {y:.3f} 0.08"><freejoint/>'
        f'<geom name="toy{i}" type="{toy.shape}" size="{size}" mass="{toy.mass}" friction="{toy.friction} 0.01 0.0005" class="toy"/></body>'
    )


def build(toys: tuple[Toy, ...] = TRAINING_TOYS) -> str:
    """MJCF of the arm on a table with a box for toys and the given toys."""
    # Bits: 1 robot, 2 toy, 4 table. Toys touch everything; of the robot only the hand touches the table.
    return f"""<mujoco model="ramie">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT}" iterations="8" ls_iterations="12" integrator="implicitfast" cone="pyramidal"><flag eulerdamp="disable"/></option>
  <default>
    <joint armature="0.1" damping="1" axis="0 0 1" range="-2.8973 2.8973"/>
    <general dyntype="none" biastype="affine"/>
    <default class="finger"><joint axis="0 1 0" type="slide" range="0 0.04"/></default>
    <default class="arm"><geom contype="1" conaffinity="0" friction="0.3 0.005 0.0001"/></default>
    <default class="hand"><geom contype="1" conaffinity="4" friction="0.4 0.01 0.0005" solimp="0.95 0.99 0.001" solref="0.01 1"/></default>
    <default class="table"><geom contype="4" conaffinity="0" friction="0.4 0.005 0.0001"/></default>
    <default class="toy"><geom contype="2" conaffinity="7" condim="4" solimp="0.95 0.99 0.001" solref="0.01 1"/></default>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.05" class="table"/>
{_bin()}{_LINKS}
{chr(10).join(_toy(i, t) for i, t in enumerate(toys))}
  </worldbody>
  <equality><joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.005 1"/></equality>
  <actuator>
    <position name="motor1" joint="joint1" kp="1000" kv="20" ctrlrange="-2.8973 2.8973" forcerange="-87 87"/>
    <position name="motor2" joint="joint2" kp="1000" kv="20" ctrlrange="-1.7628 1.7628" forcerange="-87 87"/>
    <position name="motor3" joint="joint3" kp="750" kv="4" ctrlrange="-2.8973 2.8973" forcerange="-87 87"/>
    <position name="motor4" joint="joint4" kp="750" kv="4" ctrlrange="-3.0718 -0.0698" forcerange="-87 87"/>
    <position name="motor5" joint="joint5" kp="300" kv="2" ctrlrange="-2.8973 2.8973" forcerange="-12 12"/>
    <position name="motor6" joint="joint6" kp="300" kv="2" ctrlrange="-0.0175 3.7525" forcerange="-12 12"/>
    <position name="motor7" joint="joint7" kp="300" kv="2" ctrlrange="-2.8973 2.8973" forcerange="-12 12"/>
    <general name="grip" joint="finger_joint1" ctrlrange="0 0.04" gainprm="350 0 0" biasprm="0 -350 -10" forcerange="-60 60"/>
  </actuator>
</mujoco>
"""
