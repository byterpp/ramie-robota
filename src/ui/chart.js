// Learning curve. Snapshots stand at even steps, like the notches of the slider under the chart.

const W = 330;
const H = 128;
const EDGE = 12; // half of the slider's thumb, so that dots stand exactly above its notches

const NS = 'http://www.w3.org/2000/svg';
const make = (name, attributes, text) => {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
};

/** Practice time in words: decisions are made 50 times a second. */
export function practice(steps) {
  const hours = steps / 50 / 3600;
  if (hours < 1) return 'nic';
  if (hours < 72) return plural(Math.round(hours), 'godzinę', 'godziny', 'godzin');
  return plural(Math.round(hours / 24), 'dzień', 'dni', 'dni');
}
export function plural(n, one, few, many) {
  const [a, b] = [n % 10, n % 100];
  return `${n} ${n === 1 ? one : a >= 2 && a <= 4 && (b < 12 || b > 14) ? few : many}`;
}

export class Chart {
  constructor(box, snapshots) {
    this.x = (i) => EDGE + (i / Math.max(1, snapshots.length - 1)) * (W - 2 * EDGE);
    this.y = (v) => 10 + (1 - v) * (H - 14);
    const svg = make('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Odsetek zabawek dostarczonych w 8 sekund na kolejnych etapach nauki' });
    for (const v of [0, 0.5, 1]) {
      svg.append(make('line', { x1: 0, x2: W, y1: this.y(v), y2: this.y(v), stroke: '#d5e3e1', 'stroke-width': 1.5 }));
      if (v) svg.append(make('text', { x: 0, y: this.y(v) - 4, fill: '#55707b' }, `${v * 100}%`));
    }
    const line = (key, color) => svg.append(make('polyline', { points: snapshots.map((s, i) => `${this.x(i)},${this.y(s[key] ?? 0)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 3, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    line('calm', '#2c6fb3');
    line('trouble', '#efb02c');
    this.mark = make('line', { y1: 6, y2: H, stroke: '#1f3440', 'stroke-width': 1.5, 'stroke-dasharray': '3 4' });
    this.dots = [['calm', '#2c6fb3'], ['trouble', '#efb02c']].map(([key, color]) => { const c = make('circle', { r: 5.5, fill: color, stroke: '#fff', 'stroke-width': 2 }); c.key = key; return c; });
    svg.append(this.mark, ...this.dots);
    box.replaceChildren(svg);
    this.snapshots = snapshots;
  }

  select(i) {
    this.mark.setAttribute('x1', this.x(i));
    this.mark.setAttribute('x2', this.x(i));
    for (const d of this.dots) { d.setAttribute('cx', this.x(i)); d.setAttribute('cy', this.y(this.snapshots[i][d.key] ?? 0)); }
  }
}

/** The last ten seconds of the critic's opinion, 0..1. */
export class Trust {
  constructor(canvas) {
    this.canvas = canvas;
    this.values = new Array(250).fill(0);
    this.smooth = 0;
  }

  push(value) {
    this.smooth += (Math.min(1, Math.max(0, value)) - this.smooth) * 0.25;
    this.values.push(this.smooth);
    this.values.shift();
  }

  draw() {
    const { canvas, values } = this;
    const g = canvas.getContext('2d');
    const { width: w, height: h } = canvas;
    g.clearRect(0, 0, w, h);
    const y = (v) => h - 8 - v * (h - 20);
    g.beginPath();
    values.forEach((v, i) => g.lineTo((i / (values.length - 1)) * (w - 14), y(v)));
    g.lineTo(w - 14, h);
    g.lineTo(0, h);
    g.fillStyle = '#d6e8e5';
    g.fill();
    g.beginPath();
    values.forEach((v, i) => g.lineTo((i / (values.length - 1)) * (w - 14), y(v)));
    g.strokeStyle = '#1f3440';
    g.lineWidth = 4;
    g.lineJoin = 'round';
    g.stroke();
    g.beginPath();
    g.arc(w - 14, y(values.at(-1)), 9, 0, Math.PI * 2);
    g.fillStyle = '#d8432f';
    g.fill();
  }
}
