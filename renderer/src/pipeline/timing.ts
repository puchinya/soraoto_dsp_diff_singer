/** Phoneme timing & §31.16 phoneme_offsets resolution.
 *  Strictly enforces ordering, minimum duration, and bounds checked by soraoto_dsl `phonemesOf`. */
import type { PhraseSequence } from "../phonemizer/index.ts";
import type { Phoneme, RenderNote } from "../types.ts";

export interface ResolvedTiming {
  /** Adjusted phoneme duration per token in seconds (including SP rests). */
  tokenDurSec: Float32Array;
  /** Adjusted phoneme duration per token in vocoder frames (integer >= 1). */
  tokenDurFrames: BigInt64Array;
  /** Adjusted word/rest duration per word in vocoder frames; sum(wordDurFrames) === totalFrames. */
  wordDurFrames: BigInt64Array;
  /** Total vocoder frames across all tokens. */
  totalFrames: number;
  /** Lead samples at request.sample_rate before phrase t=0. */
  leadSamples: number;
  /** Start time of the first token (leading SP) in seconds relative to phrase t=0 (<= 0). */
  originSec: number;
  /** §31.16 phoneme timing report for every note's phonemes. */
  phonemes: Phoneme[];
}

const DEFAULT_CONSONANT_SEC = 0.065;
const MAX_LEAD_SEC = 9.5;

/** Computes default (un-offset) token durations when `dur.onnx` is unavailable or returns raw durations. */
export function defaultTokenDurations(seq: PhraseSequence, velocityScale = 1.0): Float32Array {
  const out = new Float32Array(seq.tokens.length);
  const consSec = DEFAULT_CONSONANT_SEC / Math.max(0.25, velocityScale);
  let tok = 0;
  for (let w = 0; w < seq.wordDiv.length; w++) {
    const div = Number(seq.wordDiv[w]);
    const dur = seq.wordDurSec[w];
    if (seq.noteRest[w] || div <= 1) {
      out[tok] = Math.max(0.01, dur);
    } else {
      const noteIdx = seq.tokenNote[tok];
      const consonants = noteIdx >= 0 ? seq.notePhonemes[noteIdx].consonantCount : div - 1;
      const eachCons = Math.min(consSec, (dur * 0.6) / Math.max(1, consonants));
      const vowelDur = Math.max(0.01, dur - eachCons * consonants);
      for (let k = 0; k < div; k++) {
        out[tok + k] = k < consonants ? eachCons : vowelDur / Math.max(1, div - consonants);
      }
    }
    tok += div;
  }
  return out;
}

/** Converts predicted phoneme durations (seconds per token) and user `phoneme_offsets`
 *  into final frame durations, `lead` samples, and §31.16 `Phoneme[]`. */
export function resolveTiming(
  notes: RenderNote[],
  seq: PhraseSequence,
  predictedDurSec: Float32Array,
  sampleRate: number,
  frameHz: number,
  phraseLengthSamples: number,
): ResolvedTiming {
  const maxSample = phraseLengthSamples + Math.floor(30 * sampleRate);
  const minSample = -Math.floor(MAX_LEAD_SEC * sampleRate);

  interface Placed {
    tokenIdx: number;
    note: number;
    index: number;
    phoneme: string;
    baseStart: number;
    baseEnd: number;
    start: number;
    end: number;
    offset: number;
    afterOffset: number;
  }

  // 1. Place each note's phonemes around its note start (consonants lead before note start).
  const placed: Placed[] = [];
  let tok = 0;
  for (let w = 0; w < seq.wordDiv.length; w++) {
    const div = Number(seq.wordDiv[w]);
    if (seq.noteRest[w]) {
      tok += div;
      continue;
    }
    const noteIdx = seq.tokenNote[tok];
    const note = notes[noteIdx];
    const consCount = seq.notePhonemes[noteIdx].consonantCount;
    let leadConsSamples = 0;
    const durs: number[] = [];
    for (let k = 0; k < div; k++) {
      const s = Math.max(1, Math.round(predictedDurSec[tok + k] * sampleRate));
      durs.push(s);
      if (k < consCount) leadConsSamples += s;
    }
    // Consonants precede the note's nominal start; vowels fill from note.start to note.end.
    const by = (i: number) => note.phonemes.find((p) => p.index === i)?.offset ?? 0;
    let cur = note.start - leadConsSamples;
    const vowelCount = Math.max(1, div - consCount);
    const vowelSpan = Math.max(vowelCount, note.end - note.start);
    for (let k = 0; k < div; k++) {
      const isCons = k < consCount;
      const baseStart = isCons ? cur : note.start + Math.round(((k - consCount) * vowelSpan) / vowelCount);
      const baseEnd = isCons
        ? cur + durs[k]
        : k === div - 1
          ? Math.max(baseStart + 1, note.end)
          : note.start + Math.round(((k - consCount + 1) * vowelSpan) / vowelCount);
      cur = baseEnd;
      placed.push({
        tokenIdx: tok + k,
        note: noteIdx,
        index: k,
        phoneme: seq.tokens[tok + k],
        baseStart: Math.max(minSample, Math.min(maxSample - 1, baseStart)),
        baseEnd: Math.max(minSample + 1, Math.min(maxSample, Math.max(baseStart + 1, baseEnd))),
        start: 0,
        end: 0,
        offset: by(k),
        afterOffset: by(div),
      });
    }
    tok += div;
  }

  // 2. Prevent overlaps in base positions between sequential phonemes (notes starting together don't follow each other).
  const nextOf = placed.map((p, i) => {
    const q = placed[i + 1];
    return q && (q.note === p.note || notes[q.note].start > notes[p.note].start) ? q : null;
  });
  const joined: boolean[] = new Array(placed.length).fill(false);

  for (let i = 0; i < placed.length; i++) {
    const p = placed[i];
    const q = nextOf[i];
    if (!q) continue;
    q.baseStart = Math.max(q.baseStart, p.baseStart + 1);
    if (q.baseEnd <= q.baseStart) q.baseEnd = q.baseStart + 1;
    joined[i] = q.note === p.note || q.baseStart <= p.baseEnd;
    if (joined[i]) p.baseEnd = q.baseStart;
  }

  // 3. Apply §31.16 offsets while preserving strict ordering and >= 1 sample length.
  for (let i = 0; i < placed.length; i++) {
    const p = placed[i];
    const prev = i > 0 && nextOf[i - 1] === p ? placed[i - 1] : null;
    const lower = prev ? prev.start + 1 : minSample;
    const upper = maxSample - (placed.length - i);
    p.start = Math.max(lower, Math.min(upper, p.baseStart + p.offset));
  }
  for (let i = 0; i < placed.length; i++) {
    const p = placed[i];
    const q = nextOf[i];
    if (joined[i] && q) {
      p.end = Math.max(p.start + 1, q.start);
    } else {
      const cap = q ? q.start : maxSample;
      p.end = Math.max(p.start + 1, Math.min(cap, p.baseEnd + p.afterOffset));
    }
  }

  // 4. Rebuild full token durations (including SP rests) aligned with adjusted phoneme positions.
  const firstStartSamples = placed.length > 0 ? Math.min(0, ...placed.map((p) => p.start)) : 0;
  const leadingSpSec = Math.max(0.05, seq.wordDurSec[0] ?? 0.15);
  const originSamples = Math.max(minSample, Math.round(firstStartSamples - leadingSpSec * sampleRate));
  const leadSamples = Math.max(0, -originSamples);

  const tokenDurSec = new Float32Array(seq.tokens.length);
  const placedByToken = new Map<number, Placed>();
  for (const p of placed) placedByToken.set(p.tokenIdx, p);

  let cursorSample = originSamples;
  for (let i = 0; i < seq.tokens.length; i++) {
    const p = placedByToken.get(i);
    if (p) {
      tokenDurSec[i] = Math.max(1 / frameHz, (p.end - p.start) / sampleRate);
      cursorSample = p.end;
    } else {
      // SP rest: span to next placed phoneme, or trailing pad if at the end.
      let nextStart: number | null = null;
      for (let j = i + 1; j < seq.tokens.length; j++) {
        const q = placedByToken.get(j);
        if (q) {
          nextStart = q.start;
          break;
        }
      }
      const spanSamples = nextStart !== null ? Math.max(1, nextStart - cursorSample) : Math.round(0.15 * sampleRate);
      tokenDurSec[i] = Math.max(1 / frameHz, spanSamples / sampleRate);
      cursorSample += spanSamples;
    }
  }

  const tokenDurFrames = new BigInt64Array(seq.tokens.length);
  let totalFrames = 0;
  for (let i = 0; i < seq.tokens.length; i++) {
    const f = Math.max(1, Math.round(tokenDurSec[i] * frameHz));
    tokenDurFrames[i] = BigInt(f);
    totalFrames += f;
  }

  // Sum tokenDurFrames per word so sum(wordDurFrames) === sum(tokenDurFrames) === totalFrames (required by pitch.onnx).
  const wordDurFrames = new BigInt64Array(seq.wordDiv.length);
  let tCursor = 0;
  for (let w = 0; w < seq.wordDiv.length; w++) {
    const div = Number(seq.wordDiv[w]);
    let sum = 0n;
    for (let k = 0; k < div; k++) sum += tokenDurFrames[tCursor + k];
    wordDurFrames[w] = sum;
    tCursor += div;
  }

  const phonemes: Phoneme[] = placed.map((p) => ({
    note: p.note,
    index: p.index,
    phoneme: p.phoneme,
    start: p.start,
    end: p.end,
    base_start: p.baseStart,
    base_end: p.baseEnd,
  }));

  return {
    tokenDurSec,
    tokenDurFrames,
    wordDurFrames,
    totalFrames,
    leadSamples,
    originSec: originSamples / sampleRate,
    phonemes,
  };
}
