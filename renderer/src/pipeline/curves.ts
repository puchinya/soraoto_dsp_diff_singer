/** Parameter lane sampling and frame-level F0 / pitch_curve construction. */
import { EXPRESSION_PITCH, type RenderNote, type RenderParameterLane } from "../types.ts";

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
): { midi: Float32Array; bendSemitones: Float32Array; hasUserBend: Uint8Array } {
  const midi = new Float32Array(totalFrames);
  const bendSemitones = new Float32Array(totalFrames);
  const hasUserBend = new Uint8Array(totalFrames);

  if (notes.length === 0) {
    midi.fill(60);
    return { midi, bendSemitones, hasUserBend };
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
      hasUserBend[f] = 1;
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

  return { midi, bendSemitones, hasUserBend };
}

export function midiToHz(midi: Float32Array): Float32Array {
  const hz = new Float32Array(midi.length);
  for (let i = 0; i < midi.length; i++) {
    hz[i] = 440 * Math.pow(2, (midi[i] - 69) / 12);
  }
  return hz;
}
