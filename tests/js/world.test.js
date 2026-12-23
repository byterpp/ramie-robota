// The whole robot in ordinary Node: the same physics (WebAssembly), network and foreman as on the page.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
import { LEAD, HOME, observe } from '../../src/brain/observe.js';
import { Network } from '../../src/brain/network.js';
import { Foreman, inBin } from '../../src/world/foreman.js';
import { TOYS, reachOf, scatter } from '../../src/world/toys.js';
import { BIN, DT, SUBSTEPS, World, halfExtents, handForce } from '../../src/world/world.js';

const read = (path) => fs.readFileSync(new URL(path, import.meta.url));
const mujoco = await loadMujoco();
const scene = read('../../public/scena.xml').toString();
const files = JSON.parse(read('../../src/data/nauka.json'));
const load = (name) => { const b = read(`../../public/sieci/${name}`); return new Network(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const best = load(files.at(-1).file);
const seeded = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const STEP = DT * SUBSTEPS;

function setUp(seed, list = TOYS, options = {}) {
  const toys = scatter(list, seeded(seed));
  const world = new World(mujoco, scene, toys, options);
  toys.forEach((t, i) => world.placeToy(i, t.pos, t.quat));
  return world;
}

/** Runs the robot for some seconds; `each(t)` may return a function giving forces, and an offered toy. Returns what happened. */
function play(world, network, seconds, each = () => ({})) {
  const foreman = new Foreman();
  const events = [];
  for (let t = 0; t < seconds; t += STEP) {
    const { forces, offered = -1, stop } = each(t, foreman) ?? {};
    if (stop) break;
    const order = foreman.decide(world, offered, STEP);
    if (order.mode === 'network') world.act(network.act(observe(world.situation(order.target, order.goal))));
    else if (order.mode === 'open') world.act([0, 0, 0, 0, 0, 0, 0, 1]);
    else world.act([...HOME.slice(0, 7).map((h, i) => Math.max(-0.4, Math.min(0.4, (h - world.data.qpos[i]) / LEAD))), 1]);
    world.step(forces);
    events.push(...foreman.events.splice(0).map((e) => ({ ...e, t })));
  }
  return events;
}

test('toys lie on the table and stay there', () => {
  const world = setUp(1);
  for (let k = 0; k < 100; k++) world.step();
  TOYS.forEach((t, i) => {
    const { pos } = world.toy(i);
    assert.ok(pos[2] > Math.min(...halfExtents(t)) - 0.002 && pos[2] < reachOf(t) + 0.03, `${t.name}: ${pos}`);
  });
  assert.ok(world.healthy);
});

test('every toy has a side that fits the gripper', () => {
  for (const t of TOYS) assert.ok(Math.min(...halfExtents(t)) < 0.034, t.name);
});

test('fresh toys do not overlap', () => {
  for (let seed = 0; seed < 30; seed++) {
    const toys = scatter(TOYS, seeded(seed));
    toys.forEach((a, i) => toys.slice(i + 1).forEach((b) => assert.ok(Math.hypot(...a.pos.map((v, k) => v - b.pos[k])) > 0.09)));
  }
});

test('changing friction and weight does not disturb the scene', () => {
  const world = setUp(2);
  for (let k = 0; k < 60; k++) world.step();
  const before = TOYS.map((_, i) => world.toy(i).pos);
  world.change({ heavy: 4, friction: 0.42 });
  assert.ok(Math.abs(world.masses[0] - TOYS[0].mass * 4) < 1e-6);
  for (let k = 0; k < 20; k++) world.step();
  before.forEach((p, i) => assert.ok(Math.hypot(...p.map((v, k) => v - world.toy(i).pos[k])) < 0.01));
});

test('a hand holds even the lightest toy still in the air, but not with unlimited strength', () => {
  const world = setUp(3);
  const to = [0.45, 0.25, 0.3];
  for (let k = 0; k < 150; k++) world.step(() => [world.hand(0, to, 14)]);
  assert.ok(Math.hypot(...world.toy(0).pos.map((v, k) => v - to[k])) < 0.003);
  const light = TOYS.findIndex((t) => t.id === 'marble');
  for (let k = 0; k < 150; k++) world.step(() => [world.hand(light, to.map((v, q) => v + (q === 0 ? 0.1 : 0)), 14)]);
  assert.ok(Math.hypot(...world.toy(light).vel) < 0.01, 'no trembling');
  assert.ok(Math.hypot(...handForce([5, 5, 5], { pos: [0, 0, 0], vel: [0, 0, 0], spin: [0, 0, 0] }, 0.1, 1e-5, 14).force) <= 14.0001);
});

test('what lies in the box counts as put away', () => {
  assert.ok(inBin([BIN.x, BIN.y, 0.03]));
  assert.ok(!inBin([BIN.x, BIN.y, 0.3]));
  assert.ok(!inBin([0.5, 0.1, 0.03]));
});

test('the robot tidies the table', () => {
  let away = 0;
  for (const seed of [11, 12, 13]) {
    const world = setUp(seed);
    play(world, best, 75, () => ({ stop: TOYS.every((_, i) => inBin(world.toy(i).pos)) }));
    away += TOYS.filter((_, i) => inBin(world.toy(i).pos)).length;
  }
  assert.ok(away >= 25, `${away} of 27 toys put away`);
});

test('it takes a toy from a hand in the air', () => {
  let taken = 0;
  [[0.5, 0.2, 0.3], [0.4, -0.1, 0.35], [0.6, 0, 0.24], [0.45, 0.3, 0.26], [0.55, -0.15, 0.4]].forEach((to, n) => {
    const world = setUp(20 + n);
    const toy = n * 2 % TOYS.length;
    world.placeToy(toy, to);
    let held = 0;
    play(world, best, 10, () => {
      held = world.holds(toy) ? held + STEP : 0;
      if (held > 0.3) { taken++; return { stop: true }; }
      return { offered: toy, forces: () => [world.hand(toy, to, 16)] };
    });
  });
  assert.ok(taken >= 4, `${taken} of 5 taken`);
});

test('after a toy is snatched from it, it picks it up again', () => {
  let back = 0;
  for (const seed of [31, 32, 33, 34]) {
    const world = setUp(seed, TOYS.slice(0, 1));
    let phase = 'first';
    let left = 0.7;
    let to;
    const events = play(world, best, 20, () => {
      if (phase === 'first' && world.holds(0) && world.toy(0).pos[2] > 0.12) { phase = 'pull'; const { pos } = world.toy(0); to = [Math.max(0.35, Math.min(0.6, pos[0] + 0.1)), Math.min(0.3, pos[1] + 0.3), 0.15]; }
      if (phase === 'pull') {
        left -= STEP;
        if (left <= 0) phase = 'free';
        return { forces: () => [world.hand(0, to, 26)] };
      }
      return { stop: inBin(world.toy(0).pos) };
    });
    if (phase === 'free' && events.some((e) => e.kind === 'dropped')) back++;
  }
  assert.ok(back >= 3, `${back} of 4 put away in the end`);
});

test('before learning it can do none of this', () => {
  const world = setUp(11);
  play(world, load(files[0].file), 15);
  assert.equal(TOYS.filter((_, i) => inBin(world.toy(i).pos)).length, 0);
});
