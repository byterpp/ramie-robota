// Wood and paint, drawn in code: no image files.
import * as THREE from 'three';

function seeded(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function canvas(size, draw) {
  const c = Object.assign(document.createElement('canvas'), { width: size, height: size });
  draw(c.getContext('2d'), size);
  return c;
}

function texture(c, color = true) {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

/** Boards with grain. Returns a colour map and a map of roughness. */
export function boards({ size = 1024, planks = 7, base = [214, 178, 132], seed = 4 } = {}) {
  const random = seeded(seed);
  const color = canvas(size, (g) => {
    const h = size / planks;
    for (let p = 0; p < planks; p++) {
      const shade = (random() - 0.5) * 20;
      g.fillStyle = `rgb(${base.map((v) => Math.round(v + shade)).join(',')})`;
      g.fillRect(0, p * h, size, h);
      const knots = Array.from({ length: random() < 0.6 ? 1 : 0 }, () => [random() * size, (p + 0.3 + random() * 0.4) * h, 5 + random() * 9]);
      const lines = 34;
      for (let i = 0; i < lines; i++) {
        const y0 = p * h + ((i + random() * 0.8) / lines) * h;
        const phase = random() * 6;
        const wave = 1 + random() * 3;
        g.strokeStyle = `rgba(${110 + random() * 40}, ${70 + random() * 30}, ${35 + random() * 20}, ${0.05 + random() * 0.17})`;
        g.lineWidth = 0.6 + random() * 1.8;
        g.beginPath();
        for (let x = 0; x <= size; x += 12) {
          let y = y0 + Math.sin((x / size) * Math.PI * 2 + phase) * wave;
          for (const [kx, ky, r] of knots) { const d = Math.hypot((x - kx) * 0.35, y - ky); y += Math.sign(y - ky) * r * 1.5 * Math.exp(-(d * d) / (r * r * 7)); }
          y = Math.min((p + 1) * h - 1, Math.max(p * h + 1, y));
          if (x) g.lineTo(x, y); else g.moveTo(x, y);
        }
        g.stroke();
      }
      for (const [kx, ky, r] of knots) {
        const k = g.createRadialGradient(kx, ky, 0, kx, ky, r);
        k.addColorStop(0, 'rgba(84,48,24,.75)');
        k.addColorStop(1, 'rgba(120,76,40,0)');
        g.fillStyle = k;
        g.beginPath();
        g.ellipse(kx, ky, r * 1.5, r, 0, 0, Math.PI * 2);
        g.fill();
      }
      g.fillStyle = 'rgba(70,42,20,.5)';
      g.fillRect(0, p * h - 1, size, 2);
    }
  });
  return texture(color);
}

/** One side of a painted block: a lighter frame and, on lettered blocks, a big letter. */
export function blockFace(color, letter) {
  return texture(canvas(256, (g, s) => {
    g.fillStyle = color;
    g.fillRect(0, 0, s, s);
    const random = seeded(letter?.charCodeAt(0) ?? 9);
    for (let i = 0; i < 900; i++) { g.fillStyle = `rgba(${random() < 0.5 ? '255,255,255' : '0,0,0'},${random() * 0.035})`; g.fillRect(random() * s, random() * s, 2 + random() * 40, 1); }
    if (!letter) return;
    g.fillStyle = '#f7ead1';
    g.beginPath();
    g.roundRect(s * 0.13, s * 0.13, s * 0.74, s * 0.74, s * 0.06);
    g.fill();
    g.fillStyle = color;
    g.font = `800 ${s * 0.62}px 'Nunito Variable', sans-serif`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(letter, s * 0.5, s * 0.535);
  }));
}

export const paint = (color, map) => new THREE.MeshPhysicalMaterial({ color: map ? '#ffffff' : color, map: map ?? null, roughness: 0.42, clearcoat: 0.35, clearcoatRoughness: 0.35 });
