// The toys on the table. Sizes stay within what the arm met in training: every toy has a side that fits its 8 cm grip.
export const TOYS = [
  { id: 'A', name: 'klocek A', shape: 'box', size: [0.025, 0.025, 0.025], mass: 0.11, color: '#d8432f', letter: 'A' },
  { id: 'B', name: 'klocek B', shape: 'box', size: [0.029, 0.029, 0.029], mass: 0.15, color: '#2c6fb3', letter: 'B' },
  { id: 'C', name: 'klocek C', shape: 'box', size: [0.021, 0.021, 0.021], mass: 0.08, color: '#efb02c', letter: 'C' },
  { id: 'beam', name: 'belka', shape: 'box', size: [0.018, 0.018, 0.056], mass: 0.13, color: '#4b9a68' },
  { id: 'plank', name: 'cegiełka', shape: 'box', size: [0.026, 0.016, 0.045], mass: 0.13, color: '#e2793a' },
  { id: 'can', name: 'walec', shape: 'cylinder', size: [0.027, 0.034], mass: 0.15, color: '#8a5aa8' },
  { id: 'rod', name: 'wałek', shape: 'cylinder', size: [0.016, 0.054], mass: 0.09, color: '#d8432f' },
  { id: 'ball', name: 'piłka', shape: 'sphere', size: [0.031], mass: 0.1, color: '#efb02c' },
  { id: 'marble', name: 'piłeczka', shape: 'sphere', size: [0.022], mass: 0.06, color: '#2c6fb3' },
];

/** Radius of a sphere around a toy. */
export const reachOf = ({ shape, size }) => (shape === 'sphere' ? size[0] : Math.hypot(...size));

/** Places for a fresh throw of toys: spread over the table, in the air, none touching another. */
export function scatter(toys, random) {
  const placed = [];
  return toys.map((toy, i) => {
    for (let attempt = 0; ; attempt++) {
      const p = [0.3 + random() * 0.36, -0.26 + random() * 0.6, 0.12 + 0.03 * i];
      if (attempt > 200 || placed.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.105)) {
        placed.push(p);
        const a = random() * Math.PI;
        const tilt = random() < 0.6 ? 0 : random() * 1.5;
        return { ...toy, pos: p, quat: [Math.cos(a / 2) * Math.cos(tilt / 2), Math.cos(a / 2) * Math.sin(tilt / 2), Math.sin(a / 2) * Math.sin(tilt / 2), Math.sin(a / 2) * Math.cos(tilt / 2)] };
      }
    }
  });
}
