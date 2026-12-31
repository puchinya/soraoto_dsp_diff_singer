/** Parameter lane sampling and frame-level F0 / pitch_curve construction. */
import { EXPRESSION_PITCH, type Phoneme, type RenderNote, type RenderParameterLane } from "../types.ts";

/** Returns the first constant value of a step/enum parameter lane, or `fallback`. */
export function constantParam(lanes: RenderParameterLane[], id: number, fallback: number): number {
  const lane = lanes.find((p) => p.id === id);
  return lane && lane.values.length > 0 ? lane.values[0] : fallback;
}

/** Resamples a §31.16 parameter lane (`control_hz`) onto vocoder frames starting at `originSec`. */
export function sampleParamFrames(
  lanes: RenderParameterLane[],
  id: number,
  fallback: number,
  totalFrames: number,
  originSec: number,
  frameHz: number,
): Float32Array {
  const out = new Float32Array(totalFrames);
  const lane = lanes.find((p) => p.id === id);
  if (!lane || lane.values.length === 0) {
    out.fill(fallback);
    return out;
  }
  const vals = lane.values;
  const maxIdx = vals.length - 1;
  for (let f = 0; f < totalFrames; f++) {
    const tSec = originSec + f / frameHz;
    if (tSec <= 0) {
      out[f] = vals[0];
      continue;
    }
    const pos = tSec * lane.control_hz;
    if (pos >= maxIdx) {
      out[f] = vals[maxIdx];
    } else {
      const lo = Math.floor(pos);
      const frac = pos - lo;
      out[f] = vals[lo] + (vals[lo + 1] - vals[lo]) * frac;
    }
  }
  return out;
}

/** Builds a baseline MIDI pitch contour across vocoder frames from notes + `pitch_curve` (expression 1). */
export function buildBasePitchMidi(
  notes: RenderNote[],
  totalFrames: number,
  originSec: number,
  frameHz: number,
  sampleRate: number,
): { midi: Float32Array; bendSemitones: Float32Array } {
  const midi = new Float32Array(totalFrames);
  const bendSemitones = new Float32Array(totalFrames);

  if (notes.length === 0) {
    midi.fill(60);
    return { midi, bendSemitones };
  }

  for (let f = 0; f < totalFrames; f++) {
    const sample = (originSec + f / frameHz) * sampleRate;
    // Find covering note, or nearest note for rest frames so F0 stays smooth.
    let active: RenderNote | null = null;
    for (let i = 0; i < notes.length; i++) {
      if (sample >= notes[i].start && sample < notes[i].end) {
        active = notes[i];
        break;
      }
    }
    if (!active) {
      let best = notes[0];
      let bestDist = Infinity;
      for (const n of notes) {
        const d = sample < n.start ? n.start - sample : sample > n.end ? sample - n.end : 0;
        if (d < bestDist) {
          bestDist = d;
          best = n;
        }
      }
      midi[f] = best.pitch;
      continue;
    }

    let bend = 0;
    const pitchCurve = active.curves.find((c) => c.expression === EXPRESSION_PITCH);
    if (pitchCurve && pitchCurve.points.length > 0) {
      const pts = pitchCurve.points;
      if (sample <= pts[0][0]) {
        bend = pts[0][1];
      } else if (sample >= pts[pts.length - 1][0]) {
        bend = pts[pts.length - 1][1];
      } else {
        for (let k = 0; k < pts.length - 1; k++) {
          const [t0, v0] = pts[k];
          const [t1, v1] = pts[k + 1];
          if (sample >= t0 && sample <= t1) {
            bend = t1 > t0 ? v0 + ((v1 - v0) * (sample - t0)) / (t1 - t0) : v0;
            break;
          }
        }
      }
    }
    midi[f] = active.pitch + bend;
    bendSemitones[f] = bend;
  }

  return { midi, bendSemitones };
}

export function midiToHz(midi: Float32Array): Float32Array {
  const hz = new Float32Array(midi.length);
  for (let i = 0; i < midi.length; i++) {
    hz[i] = 440 * Math.pow(2, (midi[i] - 69) / 12);
  }
  return hz;
}

/** OpenUtau DiffSingerRenderer GENC scaling (±1.0 = ±12 semitones mapped onto random_pitch_shifting.range).
 *  Positive gender shifts the formants down (range[0]), which sounds deeper, and negative gender up (range[1]). */
export function scaleOpenUtauGender(gender: number, keyShiftRange: readonly [number, number]): number {
  const [down, up] = keyShiftRange;
  if (gender > 0) return down === 0 ? 0 : gender * (12 / down);
  if (gender < 0) return up === 0 ? 0 : -gender * (12 / up);
  return 0;
}

/** Loudness of a note without marks (mf, soraotoDSL §8), at which the voice keeps its level. */
const NORMAL_LOUDNESS = 0.65;
const LOUDNESS_RAMP_SEC = 0.02;

/** Scales the sound to the loudness of each note, from its first phoneme on. OpenUtau does the same to the finished sound with DYN. */
export function applyNoteLoudness(audio: Float32Array, notes: RenderNote[], phonemes: Phoneme[], lead: number, sampleRate: number): void {
  const steps = notes
    .map((n, i) => ({ at: (phonemes.find((p) => p.note === i)?.start ?? n.start) + lead, gain: n.velocity / NORMAL_LOUDNESS }))
    .sort((a, b) => a.at - b.at);
  if (steps.every((s) => s.gain === 1)) return;
  const ramp = LOUDNESS_RAMP_SEC * sampleRate;
  let next = 0;
  let from = steps[0].gain;
  let to = from;
  let since = 0;
  for (let i = 0; i < audio.length; i++) {
    const gain = from + (to - from) * Math.min(1, (i - since) / ramp);
    for (; next < steps.length && steps[next].at <= i; next++) {
      from = gain;
      to = steps[next].gain;
      since = i;
    }
    audio[i] *= gain;
  }
}

function linearF(x0: number, x1: number, y0: number, y1: number, x: number): number {
  if (x1 - x0 < 0.001) return y1;
  return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
}

/** OpenUtau DiffSingerUtils.ResampleCurve(curve, length, sourceFrameMs, targetFrameMs). */
export function resampleCurve(
  curve: Float32Array,
  length: number,
  sourceFrameMs?: number,
  targetFrameMs?: number,
): Float32Array {
  if (curve.length === 0 || length <= 0) return new Float32Array(Math.max(0, length));
  if (
    length === curve.length &&
    (sourceFrameMs === undefined || targetFrameMs === undefined || Math.abs(sourceFrameMs - targetFrameMs) < 0.001)
  ) {
    return curve;
  }
  if (length === 1) return Float32Array.from([curve[0]]);
  const out = new Float32Array(length);
  const useTimeScale =
    sourceFrameMs !== undefined &&
    targetFrameMs !== undefined &&
    sourceFrameMs > 0 &&
    targetFrameMs > 0 &&
    curve.length > 1;
  for (let i = 0; i < length; i++) {
    const x = useTimeScale
      ? Math.min(curve.length - 1, (i * targetFrameMs!) / sourceFrameMs!)
      : (i / (length - 1)) * (curve.length - 1);
    const x0 = Math.floor(x);
    const x1 = Math.min(x0 + 1, curve.length - 1);
    out[i] = linearF(x0, x1, curve[x0], curve[x1], x);
  }
  return out;
}

/** OpenUtau DiffSingerUtils.ResamplePaddedCurve: resamples head, body, and tail separately across module frame rates. */
export function resamplePaddedCurve(
  curve: Float32Array,
  targetLength: number,
  sourceHeadFrames: number,
  sourceTailFrames: number,
  targetHeadFrames: number,
  targetTailFrames: number,
  sourceFrameMs: number,
  targetFrameMs: number,
): Float32Array {
  if (curve.length === 0 || targetLength <= 0) return new Float32Array(Math.max(0, targetLength));
  if (
    targetLength === curve.length &&
    sourceHeadFrames === targetHeadFrames &&
    sourceTailFrames === targetTailFrames &&
    Math.abs(sourceFrameMs - targetFrameMs) < 0.001
  ) {
    return curve;
  }
  const sourceBodyFrames = curve.length - sourceHeadFrames - sourceTailFrames;
  const targetBodyFrames = targetLength - targetHeadFrames - targetTailFrames;
  if (sourceBodyFrames < 0 || targetBodyFrames < 0) {
    return resampleCurve(curve, targetLength, sourceFrameMs, targetFrameMs);
  }
  const out = new Float32Array(targetLength);
  const copySeg = (srcStart: number, srcLen: number, dstStart: number, dstLen: number) => {
    if (dstLen <= 0) return;
    if (srcLen <= 0) {
      out.fill(0, dstStart, dstStart + dstLen);
      return;
    }
    const seg = resampleCurve(curve.subarray(srcStart, srcStart + srcLen), dstLen, sourceFrameMs, targetFrameMs);
    out.set(seg, dstStart);
  };
  copySeg(0, sourceHeadFrames, 0, targetHeadFrames);
  copySeg(sourceHeadFrames, sourceBodyFrames, targetHeadFrames, targetBodyFrames);
  copySeg(curve.length - sourceTailFrames, sourceTailFrames, targetLength - targetTailFrames, targetTailFrames);
  return out;
}
