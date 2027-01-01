/** Compares two renderings of one score, each a prefix of files from openutau-render or soraoto-render.ts. */
import { readFileSync } from "node:fs";

interface Side { startMs: number; rate: number; audio: Float32Array; phonemes: { name: string; ms: number; end: number }[]; pitch: (ms: number) => number; breathiness: (ms: number) => number; tension: (ms: number) => number }
const f32 = (file: string) => { const b = readFileSync(file); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
/** Reads a curve between its points. */
function curve(ms: number[], values: number[]) {
  return (t: number) => {
    let i = ms.findIndex((m) => m > t);
    if (i < 0) return values.at(-1)!;
    if (i === 0) return values[0];
    return values[i - 1] + ((values[i] - values[i - 1]) * (t - ms[i - 1])) / (ms[i] - ms[i - 1]);
  };
}
const frames = (startMs: number, frameMs: number, values: number[]) => curve(values.map((_, i) => startMs + i * frameMs), values);

function load(prefix: string): Side {
  const j = JSON.parse(readFileSync(prefix + ".json", "utf8"));
  if (j.openutau) {
    if (j.phrases.length !== 1) throw new Error("Only one phrase can be compared");
    const p = j.phrases[0];
    return {
      startMs: p.startMs, rate: p.sampleRate, audio: f32(p.file),
      phonemes: p.phonemes.map((q: any) => ({ name: q.phoneme, ms: q.startMs, end: q.endMs })),
      pitch: curve(p.pitchMs, p.pitch),
      breathiness: frames(p.startMs, p.varianceFrameMs, p.breathiness), tension: frames(p.startMs, p.varianceFrameMs, p.tension),
    };
  }
  const models: any[] = Object.values(j.trace);
  const acoustic = models.find((m) => m.out.mel).in;
  const frameMs = 512000 / 44100;
  const ms = (sample: number) => j.originMs + (sample / j.sampleRate) * 1000;
  const lane = (v: number[]) => frames(j.startMs, frameMs, v);
  return {
    startMs: j.startMs, rate: j.sampleRate, audio: f32(prefix + ".f32"),
    phonemes: j.phonemes.map((p: any) => ({ name: p.phoneme, ms: ms(p.start), end: ms(p.end) })),
    // The vocoder gets the pitch without the tone shift, as the curve of OpenUtau.
    pitch: lane(models.find((m) => "f0" in m.in && !m.out.mel).in.f0.data.map((f: number) => 69 + 12 * Math.log2(f / 440))),
    breathiness: lane(acoustic.breathiness.data), tension: lane(acoustic.tension.data),
  };
}

const N = 2048;
/** Power spectrum by a radix-2 FFT. */
function spectrum(x: Float64Array): Float64Array {
  const re = x.slice(), im = new Float64Array(N);
  for (let i = 1, j = 0; i < N; i++) { let bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) [re[i], re[j]] = [re[j], re[i]]; }
  for (let len = 2; len <= N; len *= 2) for (let k = 0; k < len / 2; k++) {
    const a = (-2 * Math.PI * k) / len, c = Math.cos(a), s = Math.sin(a);
    for (let i = k; i < N; i += len) { const o = i + len / 2, r = re[o] * c - im[o] * s, m = re[o] * s + im[o] * c; re[o] = re[i] - r; im[o] = im[i] - m; re[i] += r; im[i] += m; }
  }
  return Float64Array.from({ length: N / 2 }, (_, i) => re[i] ** 2 + im[i] ** 2);
}
const mel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
/** Levels in dB of 80 mel bands from 40 Hz to 16 kHz, and the whole level, at a time. */
function levels(s: Side, ms: number) {
  const centre = ((ms - s.startMs) / 1000) * s.rate, x = new Float64Array(N);
  for (let i = 0; i < N; i++) x[i] = (s.audio[Math.round(centre) - N / 2 + i] ?? 0) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
  const p = spectrum(x), bands = new Float64Array(80), lo = mel(40), width = (mel(16000) - lo) / 81;
  for (let i = 1; i < N / 2; i++) { const at = (mel((i * s.rate) / N) - lo) / width; for (let b = Math.max(0, Math.ceil(at) - 2); b < Math.min(80, at); b++) bands[b] += p[i] * Math.max(0, 1 - Math.abs(at - b - 1)); }
  return { bands: Array.from(bands, (v) => 10 * Math.log10(v + 1e-7)), level: 10 * Math.log10(p.reduce((a, b) => a + b) + 1e-7) };
}

const mean = (v: number[]) => v.reduce((x, y) => x + y, 0) / v.length;
const sum = (v: number[]) => { const s = v.map(Math.abs).sort((x, y) => x - y); return { mean: +mean(s).toFixed(4), p95: +s[Math.floor(s.length * 0.95)].toFixed(4), max: +s.at(-1)!.toFixed(4), bias: +mean(v).toFixed(4) }; };

/** Differences b - a, sampled every 5 ms: the mean, the 95th percentile and the largest of the amounts, and the mean with its sign. */
export function compare(first: string, second: string) {
  const [a, b] = [load(first), load(second)];
  if (a.phonemes.map((p) => p.name).join() !== b.phonemes.map((p) => p.name).join()) throw new Error(`Other phonemes: ${a.phonemes.map((p) => p.name)} | ${b.phonemes.map((p) => p.name)}`);
  const from = a.phonemes[0].ms, to = a.phonemes.at(-1)!.end, times: number[] = [];
  for (let t = from; t < to; t += 5) times.push(t);
  const vowel = (t: number) => a.phonemes.some((p) => /\/[aeiouN]$/.test(p.name) && t > p.ms + 20 && t < p.end - 20);
  if (!times.some(vowel)) throw new Error("No phoneme is a vowel with the prefix of its language, like ja/a");
  const la = times.map((t) => levels(a, t)), lb = times.map((t) => levels(b, t));
  return {
    startMs: sum(a.phonemes.map((p, i) => b.phonemes[i].ms - p.ms)),
    pitchCents: sum(times.filter(vowel).map((t) => 100 * (b.pitch(t) - a.pitch(t)))),
    breathinessDb: sum(times.map((t) => b.breathiness(t) - a.breathiness(t))),
    tension: sum(times.map((t) => b.tension(t) - a.tension(t))),
    levelDb: sum(times.map((_, i) => lb[i].level - la[i].level)),
    melDb: sum(times.flatMap((_, i) => lb[i].bands.map((v, k) => v - la[i].bands[k]))),
  };
}
