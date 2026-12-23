// Tells the network which toy to fetch and opens the gripper over the box. Everything in between,
// reaching, grasping, carrying and starting again after trouble, is up to the network.
import { BIN } from './world.js';

const REACH = 0.76;      // metres from the base of the arm
const OPEN_FOR = 0.36;   // seconds with the gripper open over the box
const BREATH = 0.9;      // seconds of rest between toys, so that a person can join in

const flat = (p) => Math.hypot(p[0], p[1]);
export const inBin = (p) => Math.abs(p[0] - BIN.x) < BIN.half + 0.01 && Math.abs(p[1] - BIN.y) < BIN.half + 0.01 && p[2] < BIN.height + 0.03;

export class Foreman {
  constructor() {
    this.target = -1;
    this.goal = [BIN.x, BIN.y, 0.3];
    this.opening = 0;
    this.resting = 0;
    this.there = 0;
    this.since = 0;     // seconds spent on this toy
    this.had = 0;       // seconds of the present grip
    this.without = 0;   // seconds since the fingers last had it
    this.skip = new Map(); // toys given up for a while
    this.events = [];
  }

  /** Can the arm fetch the toy at all? */
  reachable(world, i, offered) {
    const p = world.toy(i).pos;
    return !inBin(p) && flat(p) < REACH && flat(p) > 0.24 && p[0] > 0.05 && p[2] < (offered ? 0.5 : 0.3) && p[2] > -0.02;
  }

  /** The offered toy first, then the one it already has, then the nearest. */
  choose(world, offered, dt) {
    for (const [i, left] of this.skip) if (left <= dt) this.skip.delete(i); else this.skip.set(i, left - dt);
    if (offered >= 0 && offered !== this.target && !world.holds(this.target < 0 ? offered : this.target) && this.reachable(world, offered, true)) return offered;
    if (this.target >= 0 && !this.skip.has(this.target) && this.reachable(world, this.target, true)) return this.target;
    const g = world.grip.pos;
    let best = -1;
    let least = Infinity;
    world.toys.forEach((_, i) => {
      if (this.skip.has(i) || !this.reachable(world, i, i === offered)) return;
      const p = world.toy(i).pos;
      const d = Math.hypot(p[0] - g[0], p[1] - g[1], p[2] - g[2]);
      if (d < least) { least = d; best = i; }
    });
    return best;
  }

  /**
   * One decision. Returns what to do: { mode: 'network', target, goal }, { mode: 'open' } or { mode: 'rest' }.
   * Events ('grasp', 'lost', 'dropped') pile up in `events` for the scoreboard.
   */
  decide(world, offered, dt) {
    if (this.opening > 0) {
      this.opening -= dt;
      if (this.opening > 0) return { mode: 'open' };
      this.target = -1;
      this.resting = BREATH;
    }
    this.resting -= dt;
    if (this.resting > 0 && offered < 0) return { mode: 'rest' };
    const next = this.choose(world, offered, dt);
    if (next !== this.target) {
      this.target = next;
      this.there = 0;
      this.since = 0;
      this.had = 0;
      this.without = 0;
    }
    if (next < 0) return { mode: 'rest' };
    this.since += dt;
    const has = world.holds(next);
    // A grip counts after half a second and is lost after a quarter without it: fingers often adjust.
    if (has) {
      if (this.had < 0.5 && this.had + dt >= 0.5) this.events.push({ kind: 'grasp', toy: next });
      this.had += dt;
      this.without = 0;
    } else if (this.had > 0 && (this.without += dt) > 0.25) {
      if (this.had >= 0.5) this.events.push({ kind: 'lost', toy: next });
      this.had = 0;
    }
    const p = world.toy(next).pos;
    const near = has && Math.abs(p[0] - BIN.x) < 0.075 && Math.abs(p[1] - BIN.y) < 0.075 && p[2] > BIN.height + 0.05;
    this.there = near ? this.there + dt : 0;
    if (this.there > 0.12 && offered !== next) {
      this.events.push({ kind: 'dropped', toy: next });
      this.opening = OPEN_FOR;
      return { mode: 'open' };
    }
    // Some toys end up where the arm cannot get them, for example leaning on the box. Try another one first.
    if (this.since > 14 && !has && offered !== next) {
      this.skip.set(next, 10);
      this.target = -1;
    }
    return { mode: 'network', target: next, goal: this.goal };
  }
}
