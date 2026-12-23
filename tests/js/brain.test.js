import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { applyAction, canonical, observe, quatToMat } from '../../src/brain/observe.js';
import { Network, readHalf } from '../../src/brain/network.js';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url));
const ref = JSON.parse(read('./reference.json'));
const files = JSON.parse(read('../../src/data/nauka.json'));
const last = read(`../../public/sieci/${files.at(-1).file}`);
const network = new Network(last.buffer.slice(last.byteOffset, last.byteOffset + last.byteLength));
const situation = (i) => ({
  q: ref.q[i], qd: ref.qd[i], ctrl: ref.ctrl[i], action: ref.action[i], goal: ref.goal[i],
  grip: { pos: ref.grip_pos[i], rot: quatToMat(ref.grip_quat[i]) },
  toy: { pos: ref.toy_pos[i], rot: quatToMat(ref.toy_quat[i]), vel: ref.vel[i], spin: ref.spin[i], half: ref.half[i], shape: ref.shape[i] },
});

test('the browser sees exactly what Python saw in training', () => {
  ref.obs.forEach((expected, i) => observe(situation(i)).forEach((v, k) => assert.ok(Math.abs(v - expected[k]) < 1e-4, `case ${i}, number ${k}: ${v} instead of ${expected[k]}`)));
});

test('the network gives the same answers as in Python', () => {
  // Weights are stored in 16 bits, hence the tolerance.
  ref.act.forEach((expected, i) => {
    const obs = observe(situation(i));
    network.act(obs).forEach((v, k) => assert.ok(Math.abs(v - expected[k]) < 0.02, `case ${i}, motor ${k}: ${v} instead of ${expected[k]}`));
    assert.ok(Math.abs(network.value(obs) - ref.value[i]) < 0.05 + Math.abs(ref.value[i]) * 0.01, `value ${network.value(obs)} instead of ${ref.value[i]}`);
  });
});

test('motor targets move the same way', () => {
  ref.next_ctrl.forEach((expected, i) => applyAction(ref.action[i], ref.q[i]).forEach((v, k) => assert.ok(Math.abs(v - expected[k]) < 1e-5)));
});

test('turning a cube onto itself changes nothing', () => {
  const rot = quatToMat([0.9, 0.1, -0.3, 0.29].map((v, _, q) => v / Math.hypot(...q)));
  const quarter = [[0, -1, 0, 1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, -1, 0, 1, 0], [0, 0, 1, 0, 1, 0, -1, 0, 0]];
  const mul = (a, b) => Array.from({ length: 9 }, (_, k) => [0, 1, 2].reduce((s, m) => s + a[Math.floor(k / 3) * 3 + m] * b[m * 3 + (k % 3)], 0));
  const before = canonical(rot, [0.025, 0.025, 0.025], 0);
  for (const q of quarter) {
    const after = canonical(mul(rot, q), [0.025, 0.025, 0.025], 0);
    before.axes.flat().forEach((v, k) => assert.ok(Math.abs(v - after.axes.flat()[k]) < 1e-9));
  }
  // A long block turned by a quarter is described with its sizes swapped, not as something new.
  const block = canonical(mul(rot, quarter[0]), [0.03, 0.02, 0.05], 0);
  assert.deepEqual(block.sizes, canonical(rot, [0.02, 0.03, 0.05], 0).sizes);
});

test('16-bit floats are read correctly without help from the browser', () => {
  const native = globalThis.Float16Array;
  const values = [0, 1, -2.5, 0.333251953125, 65504, 6.103515625e-5, 5.960464477539063e-8];
  const bits = new Uint16Array([0, 0x3c00, 0xc100, 0x3555, 0x7bff, 0x0400, 0x0001]);
  globalThis.Float16Array = undefined;
  try { assert.deepEqual([...readHalf(bits.buffer, 0, 7)], values.map(Math.fround)); } finally { globalThis.Float16Array = native; }
});

test('a wrong file is refused', () => {
  assert.throws(() => new Network(new ArrayBuffer(64)), /network/);
});
