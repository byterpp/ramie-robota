// The physical world in the browser: MuJoCo compiled to WebAssembly, with the scene used in training.
import { HOME, SHAPES, applyAction, column, halfWidth, quatToMat, tvec } from '../brain/observe.js';

export const DT = 0.005;
export const SUBSTEPS = 4;
export const BIN = { x: 0.4, y: -0.5, half: 0.13, height: 0.11 };
const FINGERS = 9;

/** Toys as MJCF. `size` follows MuJoCo: box half sides, cylinder radius and half height, sphere radius. */
export function toysXml(toys, { friction = 0.9, heavy = 1 } = {}) {
  return toys.map((t, i) => `<body name="toy${i}" pos="${t.pos.join(' ')}"><freejoint/><geom name="toy${i}" type="${t.shape}" size="${t.size.join(' ')}" mass="${(t.mass * heavy).toFixed(4)}" friction="${friction} 0.01 0.0005" class="toy"/></body>`).join('\n');
}

/** Half extents along the axes of a toy, the way the network is told about them. */
export function halfExtents({ shape, size }) {
  if (shape === 'box') return [...size];
  if (shape === 'cylinder') return [size[0], size[0], size[1]];
  return [size[0], size[0], size[0]];
}

const STIFFNESS = 400; // newtons per metre

/**
 * What a hand holding a toy at the point `target` does to it: a firm spring that carries the weight, with a
 * limited strength, and resistance to turning. The same as in training (outside_forces in trening/env.py),
 * and like there it has to be worked out before every step of physics.
 */
export function handForce(target, { pos, vel, spin }, mass, inertia, cap) {
  const damping = 2 * Math.sqrt(STIFFNESS * mass);
  const limit = (v, most) => { const size = Math.hypot(...v); return size > most ? v.map((x) => (x * most) / size) : v; };
  const force = [0, 1, 2].map((i) => STIFFNESS * (target[i] - pos[i]) - damping * vel[i]);
  force[2] += 9.81 * mass;
  return { force: limit(force, cap), torque: limit(spin.map((w) => (-0.2 * inertia * w) / DT), 0.1) };
}

export class World {
  /** `mujoco` is the loaded module, `scene` the text of public/scena.xml. */
  constructor(mujoco, scene, toys, options = {}) {
    Object.assign(this, { mujoco, scene, toys });
    this.options = options;
    this.build();
    this.data.qpos.set(HOME);
    this.data.ctrl.set(HOME.slice(0, 8));
    this.action = new Float32Array(8);
    this.time = 0;
    mujoco.mj_forward(this.model, this.data);
  }

  build() {
    const { mujoco } = this;
    this.model = mujoco.MjModel.from_xml_string(this.scene.replace('<!--toys-->', toysXml(this.toys, this.options)));
    this.data = new mujoco.MjData(this.model);
    const id = (type, name) => mujoco.mj_name2id(this.model, type.value ?? type, name);
    const { mjOBJ_BODY, mjOBJ_SITE } = mujoco.mjtObj;
    this.site = id(mjOBJ_SITE, 'gripper');
    this.bodies = this.toys.map((_, i) => id(mjOBJ_BODY, `toy${i}`));
    this.links = Object.fromEntries(['link0', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'hand', 'left_finger', 'right_finger'].map((n) => [n, id(mjOBJ_BODY, n)]));
    this.masses = this.bodies.map((b) => this.model.body_mass[b]);
    this.inertias = this.bodies.map((b) => (this.model.body_inertia[b * 3] + this.model.body_inertia[b * 3 + 1] + this.model.body_inertia[b * 3 + 2]) / 3);
  }

  /** Changes friction or weight of toys. The world is compiled anew and goes on from the same state. */
  change(options) {
    Object.assign(this.options, options);
    const { qpos, qvel, ctrl } = this.data;
    const state = [qpos.slice(), qvel.slice(), ctrl.slice()];
    const old = [this.data, this.model];
    this.build();
    [this.data.qpos, this.data.qvel, this.data.ctrl].forEach((to, i) => to.set(state[i]));
    this.mujoco.mj_forward(this.model, this.data);
    old.forEach((o) => o.delete());
  }

  toy(i) {
    const at = FINGERS + 7 * i;
    const dof = FINGERS + 6 * i;
    const { qpos, qvel } = this.data;
    const rot = quatToMat(qpos.slice(at + 3, at + 7));
    const w = qvel.slice(dof + 3, dof + 6);
    return {
      pos: [...qpos.slice(at, at + 3)], quat: [...qpos.slice(at + 3, at + 7)], rot, vel: [...qvel.slice(dof, dof + 3)],
      // MuJoCo keeps the spin in the frame of the body.
      spin: [0, 1, 2].map((r) => rot[r * 3] * w[0] + rot[r * 3 + 1] * w[1] + rot[r * 3 + 2] * w[2]),
      half: halfExtents(this.toys[i]), shape: SHAPES[this.toys[i].shape],
    };
  }

  placeToy(i, pos, quat = [1, 0, 0, 0], vel = [0, 0, 0]) {
    this.data.qpos.set([...pos, ...quat], FINGERS + 7 * i);
    this.data.qvel.set([...vel, 0, 0, 0], FINGERS + 6 * i);
  }

  get grip() {
    return { pos: [...this.data.site_xpos.slice(this.site * 3, this.site * 3 + 3)], rot: [...this.data.site_xmat.slice(this.site * 9, this.site * 9 + 9)] };
  }

  /** Everything the network needs to know when toy `i` is wanted at `goal`. */
  situation(i, goal) {
    const { qpos, qvel, ctrl } = this.data;
    return { q: [...qpos.slice(0, 8)], qd: [...qvel.slice(0, 8)], ctrl: [...ctrl], action: this.action, grip: this.grip, toy: this.toy(i), goal };
  }

  /** Does the gripper have the toy: is it between the fingers, keeping them apart by its own width? Same rule as in training. */
  holds(i) {
    const { pos, rot, half, shape } = this.toy(i);
    const grip = this.grip;
    const local = tvec(grip.rot, pos.map((p, k) => p - grip.pos[k])).map(Math.abs);
    const width = halfWidth(rot, half, shape, column(grip.rot, 1));
    const room = 0.012 + 0.6 * Math.hypot(...half);
    const finger = this.data.qpos[7];
    return local[1] < 0.008 && local[0] < room && local[2] < room && finger < width + 0.0025 && finger > 0.4 * width && finger - this.data.ctrl[7] > 0.003;
  }

  /** Follows an answer of the network until the next decision. */
  act(action) {
    this.data.ctrl.set(applyAction(action, this.data.qpos));
    this.action = Float32Array.from(action, (v) => Math.min(1, Math.max(-1, v)));
  }

  /** A hand that holds toy `i` at a point, as an entry for `step`. */
  hand(i, target, cap) {
    return { body: this.bodies[i], ...handForce(target, this.toy(i), this.masses[i], this.inertias[i], cap) };
  }

  /**
   * One decision long: a few steps of physics. `forces()` is asked before each of them and returns
   * a list of { body, force: [x, y, z], torque?, at? }.
   */
  step(forces = () => []) {
    const f = this.data.xfrc_applied;
    for (let k = 0; k < SUBSTEPS; k++) {
      f.fill(0);
      for (const { body, force, torque = [0, 0, 0], at } of forces()) {
        let turn = torque;
        if (at) {
          const c = this.data.xipos.slice(body * 3, body * 3 + 3);
          const r = at.map((v, q) => v - c[q]);
          turn = [torque[0] + r[1] * force[2] - r[2] * force[1], torque[1] + r[2] * force[0] - r[0] * force[2], torque[2] + r[0] * force[1] - r[1] * force[0]];
        }
        [...force, ...turn].forEach((v, q) => { f[body * 6 + q] += v; });
      }
      this.mujoco.mj_step(this.model, this.data);
    }
    this.time += DT * SUBSTEPS;
  }

  /** The arm back in its starting pose, for example after a snapshot of an early network has tied it in a knot. */
  resetArm() {
    this.data.qpos.set(HOME);
    this.data.qvel.fill(0, 0, FINGERS);
    this.data.ctrl.set(HOME.slice(0, 8));
    this.action.fill(0);
    this.mujoco.mj_forward(this.model, this.data);
  }

  get healthy() { return this.data.qpos.every(Number.isFinite); }
}
