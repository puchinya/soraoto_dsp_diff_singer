/** Windowed-sinc resampler (Blackman-Harris window) for converting vocoder audio
 *  (typically 44.1 kHz) to request.sample_rate (e.g., 48 kHz) with minimal aliasing. */

export function resampleAudio(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (input.length === 0) return new Float32Array(0);
  if (Math.abs(fromRate - toRate) < 1e-6) return input.slice();

  const ratio = toRate / fromRate;
  const outLen = Math.max(1, Math.round(input.length * ratio));
  const out = new Float32Array(outLen);
  const cutoff = Math.min(1, ratio) * 0.95;
  const halfWidth = 16;
  const a0 = 0.35875, a1 = 0.48829, a2 = 0.14128, a3 = 0.01168;

  for (let i = 0; i < outLen; i++) {
    const center = i / ratio;
    const left = Math.max(0, Math.ceil(center - halfWidth));
    const right = Math.min(input.length - 1, Math.floor(center + halfWidth));
    let sum = 0;
    let weightSum = 0;
    for (let j = left; j <= right; j++) {
      const dx = j - center;
      const u = (dx + halfWidth) / (2 * halfWidth);
      const win =
        a0 -
        a1 * Math.cos(2 * Math.PI * u) +
        a2 * Math.cos(4 * Math.PI * u) -
        a3 * Math.cos(6 * Math.PI * u);
      const x = Math.PI * dx * cutoff;
      const sinc = Math.abs(x) < 1e-9 ? cutoff : (Math.sin(x) / (Math.PI * dx));
      const w = sinc * win;
      sum += input[j] * w;
      weightSum += w;
    }
    out[i] = weightSum > 1e-12 ? sum / weightSum : 0;
  }
  return out;
}
