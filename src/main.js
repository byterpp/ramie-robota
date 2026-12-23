import '@fontsource-variable/nunito';
import './ui/style.css';
import * as THREE from 'three';
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import { HOME, LEAD, observe } from './brain/observe.js';
import { Network } from './brain/network.js';
import { Foreman, inBin } from './world/foreman.js';
import { TOYS, reachOf, scatter } from './world/toys.js';
import { DT, SUBSTEPS, World } from './world/world.js';
import { Chart, Trust, practice } from './ui/chart.js';
import { Stage, TABLE } from './view/stage.js';
import SNAPSHOTS from './data/nauka.json';

const $ = (id) => document.getElementById(id);
const canvas = $('view');
const STEP = DT * SUBSTEPS;
const stage = new Stage(canvas);
const foreman = new Foreman();
const trust = new Trust($('trust'));
const networks = new Map();
let world;
let network;
let level = SNAPSHOTS.length - 1;
let hand = null;       // the visitor's hand: { toy, at, offered, held } or { link, local, to }
let shove = null;      // a push from the button: { body, force, left }
let snatch = null;     // a pull from the button: { toy, to, left }
let spilling = null;
const away = new Map(); // toys that fell off the table: seconds until they come back
const score = { box: 0, hand: 0, lost: 0 };
let byHand = -1;       // the toy the arm took from the visitor

function say(text, seconds = 4) {
  $('help').textContent = text;
  $('help').classList.add('on');
  clearTimeout(say.timer);
  say.timer = setTimeout(() => $('help').classList.remove('on'), seconds * 1000);
}

/* ---------- network ---------- */

async function useNetwork(i) {
  level = i;
  const s = SNAPSHOTS[i];
  $('snapshot').value = i;
  $('snapshot').setAttribute('aria-valuetext', practice(s.steps) === 'nic' ? 'przed nauką' : `${practice(s.steps)} ćwiczeń`);
  chart.select(i);
  const share = (v) => `${Math.round((v ?? 0) * 100)}%`;
  $('age').textContent = s.steps === 0
    ? 'Jeszcze wcale. Rusza się na oślep.'
    : `${capital(practice(s.steps))} bez przerwy. Dostarcza ${share(s.calm)} zabawek, a gdy ktoś przeszkadza, ${share(s.trouble)}.`;
  const last = i === SNAPSHOTS.length - 1;
  $('story').textContent = last
    ? 'Nikt mu nie pokazał, jak się chwyta. Doszło do tego samo, metodą prób i błędów. Podaj mu zabawkę albo spróbuj ją wyrwać.'
    : 'Oglądasz je we wcześniejszym etapie nauki. Przesuń suwak w prawo, żeby poćwiczyło dłużej.';
  if (!networks.has(i)) {
    networks.set(i, fetch(`./sieci/${s.file}`).then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then((b) => new Network(b)));
    networks.get(i).catch(() => networks.delete(i));
  }
  const loaded = await networks.get(i);
  if (level === i) network = loaded;
}
const capital = (t) => t[0].toUpperCase() + t.slice(1);

/* ---------- toys ---------- */

function makeWorld(mujoco, scene) {
  const toys = scatter(TOYS, Math.random);
  world = new World(mujoco, scene, toys, { friction: 0.9, heavy: 1 });
  toys.forEach((t, i) => world.placeToy(i, t.pos, t.quat));
  world.mujoco.mj_forward(world.model, world.data);
  stage.makeToys(toys);
}

/** Lifts toys out of the box and rains them on the table, one by one. */
function spill() {
  if (spilling) return;
  const list = TOYS.map((_, i) => i).filter((i) => inBin(world.toy(i).pos) && hand?.toy !== i);
  if (!list.length) { say('Skrzynka jest pusta'); return; }
  spilling = { list, wait: 0 };
}

function dropSomewhere(i) {
  const others = TOYS.map((_, k) => k).filter((k) => k !== i).map((k) => world.toy(k).pos);
  let best = null;
  for (let a = 0; a < 60; a++) {
    const p = [0.32 + Math.random() * 0.32, -0.24 + Math.random() * 0.56];
    const room = Math.min(...others.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1])));
    if (!best || room > best.room) best = { p, room };
  }
  const a = Math.random() * Math.PI;
  world.placeToy(i, [...best.p, 0.3], [Math.cos(a / 2), 0, 0, Math.sin(a / 2)]);
}

/* ---------- one decision of the network, 50 times a second ---------- */

function decide() {
  const offered = hand?.toy !== undefined && hand.offered ? hand.toy : -1;
  const order = foreman.decide(world, offered, STEP);
  if (order.mode === 'network') {
    const seen = observe(world.situation(order.target, order.goal));
    world.act(network.act(seen));
    const [low, high] = SNAPSHOTS.at(-1).value ?? [0, 40];
    trust.push((network.value(seen) - low) / (high - low));
  } else if (order.mode === 'open') {
    world.act([0, 0, 0, 0, 0, 0, 0, 1]);
    trust.push(1);
  } else {
    // Nothing to do: back to the starting pose, without hurry.
    const { qpos } = world.data;
    world.act([...HOME.slice(0, 7).map((h, i) => Math.min(0.4, Math.max(-0.4, (h - qpos[i]) / LEAD))), 1]);
    trust.push(trust.smooth * 0.98);
  }
  for (const { kind, toy } of foreman.events.splice(0)) {
    if (kind === 'lost' && !inBin(world.toy(toy).pos) && foreman.opening <= 0) count('lost');
    if (kind === 'dropped') { count('box'); if (toy === byHand) { count('hand'); byHand = -1; } }
  }
}
function count(what) { score[what]++; $(`s-${what}`).textContent = score[what]; }

/** What the visitor's hand notices once per decision: a grip to let go of, a toy pulled free, time running out. */
function feel() {
  if (hand?.toy !== undefined) {
    const { pos } = world.toy(hand.toy);
    const taken = world.holds(hand.toy) && foreman.target === hand.toy;
    if (hand.left !== undefined && (hand.left -= STEP) <= 0) { release('Nie sięgnęło na czas.'); return; }
    if (hand.offered) {
      hand.held = taken ? hand.held + STEP : 0;
      const pulling = Math.hypot(...hand.at.map((v, k) => v - pos[k])) > 0.02;
      // The robot has a grip and pulls: let go, as a person would.
      if (hand.held > 0.3 && (pulling || hand.held > 0.8)) { byHand = hand.toy; release('Wzięło. Dziękuje.'); }
    } else if (!taken) {
      hand.free = (hand.free ?? 0) + STEP;
      if (hand.free > 0.35) { hand.offered = true; hand.held = 0; say('Wyrwane. Podaj z powrotem albo upuść.'); }
    }
  }
  if (shove && (shove.left -= STEP) <= 0) shove = null;
  if (snatch && (snatch.left -= STEP) <= 0) snatch = null;
}

/** Forces of hands and accidents, asked for before every step of physics. */
function forces() {
  const out = [];
  if (hand?.toy !== undefined) out.push(world.hand(hand.toy, hand.at, hand.offered ? 16 : 24));
  if (hand?.link) {
    const { from, to } = rope();
    const f = to.map((v, k) => 170 * (v - from[k]));
    const size = Math.hypot(...f);
    out.push({ body: world.links[hand.link], force: size > 75 ? f.map((v) => (v * 75) / size) : f, at: from });
  }
  if (shove) out.push({ body: shove.body, force: shove.force });
  if (snatch) out.push(world.hand(snatch.toy, snatch.to, 26));
  return out;
}

/** Things that happen by themselves: toys off the table come back, a full box is emptied. */
let full = 0;
function housekeeping() {
  TOYS.forEach((_, i) => {
    if (hand?.toy === i) return;
    const p = world.toy(i).pos;
    const off = Math.hypot(p[0] - TABLE.x, p[1] - TABLE.y) > TABLE.radius - 0.03 || !Number.isFinite(p[0]);
    if (off && !away.has(i)) away.set(i, 0.5);
    if (away.has(i)) {
      away.set(i, away.get(i) - STEP);
      if (away.get(i) <= 0) { away.delete(i); dropSomewhere(i); }
    }
  });
  if (spilling) {
    spilling.wait -= STEP;
    if (spilling.wait <= 0) {
      const i = spilling.list.shift();
      if (i !== undefined) dropSomewhere(i);
      spilling.wait = 0.16;
      if (!spilling.list.length) spilling = null;
    }
    full = 0;
  } else {
    full = TOYS.every((_, i) => inBin(world.toy(i).pos)) ? full + STEP : 0;
    if (full > 2) { say('Wszystko w skrzynce. Jeszcze raz!'); spill(); }
  }
  if (!world.healthy) { location.reload(); }
}

/* ---------- mouse and touch ---------- */

const ray = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const plane = new THREE.Plane();
const hit = new THREE.Vector3();
const toWorld = (v) => { const p = stage.world.worldToLocal(v.clone()); return [p.x, p.y, p.z]; };

function aim(event) {
  const box = canvas.getBoundingClientRect();
  pointer.set(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2);
  ray.setFromCamera(pointer, stage.camera);
}
function pick() {
  // Fingers are thick: first an exact hit, then the nearest toy within a small angle.
  const [first] = ray.intersectObjects([...stage.toys, ...stage.links.values()], true);
  let near = null;
  stage.toys.forEach((g, i) => {
    const p = g.getWorldPosition(new THREE.Vector3());
    const d = ray.ray.distanceToPoint(p) - reachOf(TOYS[i]);
    const depth = p.distanceTo(ray.ray.origin);
    if (d < depth * 0.012 && (!near || d < near.d) && (!first || depth < first.distance + 0.12)) near = { d, i };
  });
  let o = first?.object;
  while (o && o.userData.toy === undefined && !o.userData.link) o = o.parent;
  if (o?.userData.toy !== undefined) return { toy: o.userData.toy };
  if (near) return { toy: near.i };
  return o ? { link: o.userData.link, point: first.point } : null;
}

function rope() {
  const g = stage.links.get(hand.link);
  return { from: toWorld(g.localToWorld(hand.local.clone())), to: hand.to };
}

function release(text) {
  hand = null;
  stage.controls.enabled = true;
  canvas.classList.remove('held');
  stage.stretchRope(null);
  if (text) say(text, 2.5);
}

canvas.addEventListener('pointerdown', (e) => {
  if (hand?.left !== undefined) release(); // the button's hand gives way to the visitor's own
  if (!world || hand) return;
  aim(e);
  const found = pick();
  if (!found || found.link === 'link0') return;
  stage.controls.enabled = false;
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('held');
  if (found.toy !== undefined) {
    const { pos } = world.toy(found.toy);
    const gripped = world.holds(found.toy);
    hand = { toy: found.toy, id: e.pointerId, at: [...pos], offered: !gripped, held: 0, height: Math.min(0.42, Math.max(0.24, pos[2])) };
    away.delete(found.toy);
    drag(e);
    if (!gripped) say('Trzymaj w powietrzu. Robot sam po nią sięgnie.');
  } else {
    const g = stage.links.get(found.link);
    hand = { link: found.link, id: e.pointerId, local: g.worldToLocal(found.point.clone()), to: toWorld(found.point) };
    plane.setFromNormalAndCoplanarPoint(stage.camera.getWorldDirection(new THREE.Vector3()), found.point);
  }
});
function drag(e) {
  aim(e);
  if (hand.toy !== undefined) {
    // Toys travel over the table at an even height, so they are easy to hand over.
    plane.set(new THREE.Vector3(0, 1, 0), -hand.height);
    if (!ray.ray.intersectPlane(plane, hit)) return;
    const [x, y] = toWorld(hit);
    hand.at = [Math.min(0.95, Math.max(-0.5, x)), Math.min(0.8, Math.max(-0.8, y)), hand.height];
  } else if (ray.ray.intersectPlane(plane, hit)) hand.to = toWorld(hit);
}
canvas.addEventListener('pointermove', (e) => {
  if (hand && hand.left === undefined) { if (hand.id === e.pointerId) drag(e); return; }
  if (e.pointerType === 'mouse' && world && !e.buttons) { aim(e); const f = pick(); canvas.classList.toggle('over', Boolean(f) && f.link !== 'link0'); }
});
for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, (e) => { if (hand?.id === e.pointerId) release(); });
canvas.addEventListener('wheel', (e) => { if (hand?.toy !== undefined) { e.stopImmediatePropagation(); hand.height = Math.min(0.42, Math.max(0.05, hand.height - Math.sign(e.deltaY) * 0.02)); hand.at[2] = hand.height; } }, { capture: true, passive: true });

/* ---------- buttons ---------- */

$('offer').addEventListener('click', () => {
  if (hand) return;
  // A toy that is free, near the edge of the table first: those are the hardest to reach for the arm.
  const free = TOYS.map((_, i) => i).filter((i) => i !== foreman.target && !world.holds(i));
  const outside = free.filter((i) => !inBin(world.toy(i).pos));
  const list = outside.length ? outside : free;
  const toy = list[Math.floor(Math.random() * list.length)];
  const at = [0.42 + Math.random() * 0.2, -0.1 + Math.random() * 0.4, 0.24 + Math.random() * 0.16];
  hand = { toy, at, offered: true, held: 0, height: at[2], left: 15 };
  say('Trzymasz ją nad stołem. Patrz, jak po nią sięga.');
});
$('snatch').addEventListener('click', () => {
  const i = foreman.target;
  if (i < 0 || !world.holds(i)) { say('Teraz nic nie trzyma. Poczekaj, aż coś chwyci.'); return; }
  const { pos } = world.toy(i);
  const a = Math.random() * Math.PI * 2;
  snatch = { toy: i, to: [Math.min(0.62, Math.max(0.32, pos[0] + Math.cos(a) * 0.3)), Math.min(0.34, Math.max(-0.2, pos[1] + Math.sin(a) * 0.3 + 0.12)), 0.16], left: 0.7 };
});
$('shove').addEventListener('click', () => {
  const a = Math.random() * Math.PI * 2;
  const body = world.links[['link4', 'link6', 'hand'][Math.floor(Math.random() * 3)]];
  shove = { body, force: [Math.cos(a) * 65, Math.sin(a) * 65, (Math.random() - 0.4) * 50], left: 0.28 };
});
const toggle = (id, key, on, off, text) => $(id).addEventListener('click', () => {
  const now = $(id).getAttribute('aria-pressed') !== 'true';
  $(id).setAttribute('aria-pressed', String(now));
  world.change({ [key]: now ? on : off });
  if (now) say(text);
});
toggle('slippery', 'friction', 0.42, 0.9, 'Jak namydlone. Tak śliskich w treningu nie było.');
toggle('heavy', 'heavy', 4, 1, 'Cztery razy cięższe. Takich w treningu też prawie nie było.');
$('spill').addEventListener('click', spill);
$('snapshot').addEventListener('input', (e) => useNetwork(Number(e.target.value)).catch(() => say('Nie udało się pobrać tej sieci. Spróbuj jeszcze raz.')));

/* ---------- frame ---------- */

let last = performance.now();
let behind = 0;
let before = null;
function frame(now) {
  requestAnimationFrame(frame);
  behind = Math.min(0.1, behind + (now - last) / 1000);
  last = now;
  if (network) {
    while (behind >= STEP) {
      const { xpos, xquat } = world.data;
      before = { xpos: xpos.slice(), xquat: xquat.slice() };
      decide();
      feel();
      world.step(forces);
      housekeeping();
      behind -= STEP;
    }
    stage.follow(world, before, behind / STEP);
    stage.markToy(foreman.opening > 0 ? -1 : foreman.target, foreman.target < 0 ? 0 : reachOf(TOYS[foreman.target]));
    if (hand?.link) { const { from, to } = rope(); stage.stretchRope(from, to); }
    stage.hangLine(hand?.toy ?? -1);
    trust.draw();
  }
  stage.render();
}

$('snapshot').max = SNAPSHOTS.length - 1;
const chart = new Chart($('chart'), SNAPSHOTS);
$('chart-note').innerHTML = 'Zabawki dostarczone w 8 sekund: <b style="color:#245c95">w spokoju</b> i <b style="color:#8f6406">gdy ktoś przeszkadza</b>.';
new ResizeObserver(() => stage.resize()).observe(canvas);
stage.resize();
stage.frame();
requestAnimationFrame(frame);

try {
  const [mujoco, scene] = await Promise.all([
    loadMujoco({ locateFile: () => wasmUrl }),
    fetch('./scena.xml').then((r) => r.text()),
    stage.loadArm('./ramie.glb'),
    document.fonts.load("800 40px 'Nunito Variable'"),
  ]);
  makeWorld(mujoco, scene);
  await useNetwork(level);
  $('loading').classList.add('done');
  setTimeout(() => say('Złap zabawkę i przytrzymaj ją w powietrzu', 7), 2500);
} catch (error) {
  $('loading').textContent = 'Nie udało się uruchomić symulacji. Odśwież stronę w aktualnym Chrome, Edge, Firefoksie albo Safari.';
  throw error;
}
if (import.meta.env.DEV) window.app = { get world() { return world; }, foreman, stage, score, useNetwork, spill, setHand: (h) => { hand = h; }, get hand() { return hand; } };
