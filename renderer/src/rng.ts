/** Deterministic PRNG for DiffSinger diffusion noise (§31.16). */

export function hashSeed(text: string, baseSeed = 0): number {
  let h = (2166136261 ^ (baseSeed >>> 0)) >>> 0;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export class DeterministicRng {
  #state: number;

  constructor(seed: number) {
    this.#state = (seed >>> 0) || 0x9e3779b9;
  }

  /** Uniform float in (0, 1). */
  nextUniform(): number {
    // Mulberry32
    this.#state = (this.#state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.#state ^ (this.#state >>> 15), 1 | this.#state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  }

  /** Standard normal N(0, 1) via Box-Muller transform. */
  fillNormal(out: Float32Array): Float32Array {
    for (let i = 0; i < out.length; i += 2) {
      const u1 = Math.max(1e-12, this.nextUniform());
      const u2 = this.nextUniform();
      const mag = Math.sqrt(-2 * Math.log(u1));
      const angle = 2 * Math.PI * u2;
      out[i] = mag * Math.cos(angle);
      if (i + 1 < out.length) out[i + 1] = mag * Math.sin(angle);
    }
    return out;
  }
}
