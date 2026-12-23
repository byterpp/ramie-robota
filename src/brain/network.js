// The trained networks: plain matrix products, no library.
//
// File: 'RUKA', number of layers of one network (uint32), their sizes (uint32), then 16-bit floats:
// mean and scale of the observations, the actor layer by layer (weights by rows, biases), the critic the same way.

/** 16-bit floats to 32-bit; browsers learned Float16Array only recently. */
export function readHalf(buffer, offset, count) {
  if (typeof Float16Array !== 'undefined') return Float32Array.from(new Float16Array(buffer, offset, count));
  const raw = new Uint16Array(buffer, offset, count);
  return Float32Array.from(raw, (h) => {
    const sign = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 31;
    const f = h & 1023;
    return e === 0 ? sign * f * 2 ** -24 : e === 31 ? (f ? NaN : sign * Infinity) : sign * (1 + f / 1024) * 2 ** (e - 15);
  });
}

function forward(layers, input) {
  let x = input;
  layers.forEach(({ weight, bias, inputs, outputs }, l) => {
    const y = new Float32Array(outputs);
    for (let i = 0; i < outputs; i++) {
      let sum = bias[i];
      const row = i * inputs;
      for (let j = 0; j < inputs; j++) sum += weight[row + j] * x[j];
      y[i] = l === layers.length - 1 || sum > 0 ? sum : Math.exp(sum) - 1; // ELU between layers
    }
    x = y;
  });
  return x;
}

export class Network {
  constructor(buffer) {
    const head = new DataView(buffer);
    if (head.getUint32(0, false) !== 0x52554b41) throw new Error('not a file with a network');
    const count = head.getUint32(4, true);
    const sizes = Array.from({ length: count + 1 }, (_, i) => head.getUint32(8 + i * 4, true));
    let at = 8 + (count + 1) * 4;
    const take = (n) => { const v = readHalf(buffer, at, n); at += n * 2; return v; };
    this.mean = take(sizes[0]);
    this.scale = take(sizes[0]);
    const read = (last) => sizes.slice(0, -1).map((inputs, i) => {
      const outputs = i === count - 1 ? last : sizes[i + 1];
      return { inputs, outputs, weight: take(inputs * outputs), bias: take(outputs) };
    });
    this.actor = read(sizes[count]);
    this.critic = read(1);
  }

  normalize(obs) {
    return Float32Array.from(obs, (v, i) => Math.min(6, Math.max(-6, (v - this.mean[i]) * this.scale[i])));
  }

  /** Eight numbers from -1 to 1: seven joints and the gripper. */
  act(obs) {
    return forward(this.actor, this.normalize(obs)).map((v) => Math.min(1, Math.max(-1, v)));
  }

  /** How well the network expects things to go: the sum of rewards it predicts. */
  value(obs) {
    return forward(this.critic, this.normalize(obs))[0];
  }
}
