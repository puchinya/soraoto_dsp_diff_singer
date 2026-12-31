/** Windowed-sinc resampler (Blackman-Harris window) for converting vocoder audio
 *  (typically 44.1 kHz) to request.sample_rate (e.g., 48 kHz) with minimal aliasing. */

const HALF_WIDTH = 16;
const TAPS = 2 * HALF_WIDTH + 1;
/** The filters for more positions than this are not kept. */
const MOST_PHASES = 4096;

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b);
}

/** Weights of the samples from -HALF_WIDTH to HALF_WIDTH around a point `fraction` after a sample. */
function fillFilter(out: Float64Array, fraction: number, cutoff: number) {
  for (let k = 0; k < TAPS; k++) {
    const dx = k - HALF_WIDTH - fraction;
    if (dx < -HALF_WIDTH) {
      out[k] = 0;
      continue;
    }
    const u = (2 * Math.PI * (dx + HALF_WIDTH)) / (2 * HALF_WIDTH);
    const win = 0.35875 - 0.48829 * Math.cos(u) + 0.14128 * Math.cos(2 * u) - 0.01168 * Math.cos(3 * u);
    const x = Math.PI * dx * cutoff;
    out[k] = win * (Math.abs(x) < 1e-9 ? cutoff : Math.sin(x) / (Math.PI * dx));
  }
}

export function resampleAudio(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (input.length === 0) return new Float32Array(0);
  if (Math.abs(fromRate - toRate) < 1e-6) return input.slice();

  const ratio = toRate / fromRate;
  const out = new Float32Array(Math.max(1, Math.round(input.length * ratio)));
  const cutoff = Math.min(1, ratio) * 0.95;

  // Between whole rates, the positions between two samples repeat: 160 of them from 44.1 to 48 kHz.
  const phases = Number.isInteger(fromRate) && Number.isInteger(toRate) ? toRate / gcd(fromRate, toRate) : Infinity;
  const kept = phases <= MOST_PHASES;
  const filters = Array.from({ length: kept ? phases : 1 }, () => new Float64Array(TAPS));

  for (let i = 0; i < out.length; i++) {
    const center = (i * fromRate) / toRate;
    const whole = Math.floor(center);
    const filter = filters[kept ? i % phases : 0];
    if (!kept || i < phases) fillFilter(filter, center - whole, cutoff);

    const first = whole - HALF_WIDTH;
    const to = Math.min(TAPS, input.length - first);
    let sum = 0;
    let weightSum = 0;
    for (let k = Math.max(0, -first); k < to; k++) {
      sum += input[first + k] * filter[k];
      weightSum += filter[k];
    }
    out[i] = weightSum > 1e-12 ? sum / weightSum : 0;
  }
  return out;
}
