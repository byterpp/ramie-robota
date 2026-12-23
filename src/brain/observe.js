// What the network is told about the world: the same as trening/observe.py, for one arm.
// tests/js/brain.test.js compares both on numbers saved by Python.

export const OBS = 67;
export const ACT = 8;
export const LEAD = 0.1; // radians by which a motor target may lead its joint
export const HOME = [0, -0.3, 0, -2.2, 0, 1.9, 0.785, 0.04, 0.04];
export const CTRL_LOW = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0];
export const CTRL_HIGH = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04];
export const SHAPES = { box: 0, cylinder: 1, sphere: 2 };

const ORDERS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

/** Row-major 3 x 3 matrix from a unit quaternion (w, x, y, z). */
export function quatToMat([w, x, y, z]) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}
/** Transposed matrix times matrix, and times vector. */
const tmul = (a, b) => Array.from({ length: 9 }, (_, k) => { const [i, j] = [Math.floor(k / 3), k % 3]; return a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j]; });
export const tvec = (a, v) => [0, 1, 2].map((i) => a[i] * v[0] + a[3 + i] * v[1] + a[6 + i] * v[2]);
export const column = (m, j) => [m[j], m[3 + j], m[6 + j]];

/**
 * Orientation of a toy in the gripper frame, freed from the symmetries of its shape.
 * Returns three columns, each as close to the gripper axis of the same number as the shape allows,
 * and the half extents along them.
 */
export function canonical(rot, half, shape) {
  if (shape === 2) return { axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], sizes: [...half] };
  if (shape === 1) {
    let own = column(rot, 2);
    let k = 0;
    for (const i of [1, 2]) if (Math.abs(own[i]) > Math.abs(own[k])) k = i;
    if (own[k] < 0) own = own.map((v) => -v);
    const j = (k + 1) % 3;
    let b = [0, 1, 2].map((i) => (i === j ? 1 : 0) - own[j] * own[i]);
    const length = Math.max(1e-6, Math.hypot(...b));
    b = b.map((v) => v / length);
    const c = [own[1] * b[2] - own[2] * b[1], own[2] * b[0] - own[0] * b[2], own[0] * b[1] - own[1] * b[0]];
    const axes = [];
    axes[k] = own;
    axes[j] = b;
    axes[(k + 2) % 3] = c;
    const sizes = [half[0], half[0], half[0]];
    sizes[k] = half[2];
    return { axes, sizes };
  }
  let best = ORDERS[0];
  let most = -1;
  for (const order of ORDERS) {
    const score = order.reduce((s, axis, i) => s + Math.abs(rot[i * 3 + axis]), 0);
    if (score > most) { most = score; best = order; }
  }
  const axes = best.map((axis, i) => { const v = column(rot, axis); return v[i] < 0 ? v.map((x) => -x) : v; });
  return { axes, sizes: best.map((axis) => half[axis]) };
}

/** Half of the width of a toy measured along a unit vector: how far apart it keeps two flat fingers. */
export function halfWidth(rot, half, shape, along) {
  if (shape === 2) return half[0];
  const part = tvec(rot, along).map(Math.abs);
  if (shape === 0) return part[0] * half[0] + part[1] * half[1] + part[2] * half[2];
  return half[0] * Math.sqrt(Math.max(0, 1 - part[2] ** 2)) + half[2] * part[2];
}

/** `s` holds q, qd (8 values each), ctrl, action, grip {pos, rot}, toy {pos, rot, vel, spin, half, shape}, goal. Matrices are row-major. */
export function observe(s, out = new Float32Array(OBS)) {
  const { q, qd, ctrl, action, grip, toy, goal } = s;
  const { axes, sizes } = canonical(tmul(grip.rot, toy.rot), toy.half, toy.shape);
  let k = 0;
  const put = (v) => { out[k++] = clamp(v, -8, 8); };
  for (let i = 0; i < 7; i++) put(q[i] - HOME[i]);
  for (let i = 0; i < 7; i++) put(qd[i] * 0.3);
  put(q[7] * 25);
  put((q[7] - ctrl[7]) * 50);
  for (let i = 0; i < 7; i++) put((ctrl[i] - q[i]) * 10);
  grip.pos.forEach(put);
  column(grip.rot, 1).forEach(put);
  column(grip.rot, 2).forEach(put);
  for (const v of tvec(grip.rot, toy.pos.map((p, i) => p - grip.pos[i]))) put(v * 4);
  axes[1].forEach(put);
  axes[2].forEach(put);
  for (const v of sizes) put(v * 20);
  for (let i = 0; i < 3; i++) put(toy.shape === i ? 1 : 0);
  tvec(grip.rot, toy.vel).forEach(put);
  for (const v of tvec(grip.rot, toy.spin)) put(v * 0.1);
  toy.pos.forEach(put);
  for (let i = 0; i < 3; i++) put((goal[i] - toy.pos[i]) * 3);
  for (let i = 0; i < ACT; i++) put(action[i]);
  return out;
}

/** New motor targets from the network's answer; see apply_action in trening/observe.py. */
export function applyAction(action, q) {
  const next = [];
  for (let i = 0; i < 7; i++) next.push(clamp(q[i] + clamp(action[i], -1, 1) * LEAD, CTRL_LOW[i], CTRL_HIGH[i]));
  next.push((clamp(action[7], -1, 1) + 1) * 0.5 * CTRL_HIGH[7]);
  return next;
}
