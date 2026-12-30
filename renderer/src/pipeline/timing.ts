/** Phoneme timing & §31.16 phoneme_offsets resolution.
 *  Strictly enforces ordering, minimum duration, SP pruning on contiguous/overlapped transitions,
 *  cumulative frame rounding (zero drift), and bounds checked by soraoto_dsl `phonemesOf`. */
import type { PhraseSequence } from "../phonemizer/index.ts";
import type { Phoneme, RenderNote } from "../types.ts";

export interface ResolvedTiming {
  /** Final active tokens after pruning collapsed inter-note SP rests. */
  tokens: string[];
  /** Final acoustic token IDs matching `tokens`. */
  tokenIds: BigInt64Array;
  /** Final variance/pitch linguistic token IDs matching `tokens`. */
  varianceTokenIds: BigInt64Array;
  /** Final language IDs matching `tokens`. */
  languageIds: BigInt64Array;
  /** Final word_div matching active words/rests. */
  wordDiv: BigInt64Array;
  /** Final note MIDI per active word/rest. */
  noteMidi: Float32Array;
  /** Final note_rest flag per active word/rest. */
  noteRest: Uint8Array;
  /** Adjusted phoneme duration per active token in seconds. */
  tokenDurSec: Float32Array;
  /** Adjusted phoneme duration per active token in vocoder frames (integer >= 1). */
  tokenDurFrames: BigInt64Array;
  /** Adjusted word/rest duration per active word in vocoder frames; sum(wordDurFrames) === totalFrames. */
  wordDurFrames: BigInt64Array;
  /** Total vocoder frames across all active tokens. */
  totalFrames: number;
  /** Lead samples at request.sample_rate before phrase t=0. */
  leadSamples: number;
  /** Exact start time of frame 0 in seconds relative to phrase t=0 (<= 0). */
  originSec: number;
  /** §31.16 phoneme timing report for every note's phonemes. */
  phonemes: Phoneme[];
}

const DEFAULT_CONSONANT_SEC = 0.065;
const MAX_LEAD_SEC = 9.5;
const TRAILING_PAD_SEC = 0.15;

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
 *  into final pruned active token/word sequences, cumulative-rounded frame durations,
 *  sub-millisecond aligned `lead` samples, and §31.16 `Phoneme[]`. */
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

  // 4. Rebuild final active token/word sequence:
  //    - Drop any inter-note SP whose gap collapsed below 1 frame after consonant pre-utterance / offsets.
  //    - Insert an SP only when a genuine >= 1-frame silence remains between consecutive notes.
  //    - Quantize durations via cumulative end frames so drift never accumulates across a phrase.
  const spToken = seq.tokens[0] ?? "SP";
  const spId = seq.tokenIds[0] ?? 0n;
  const spVarId = seq.varianceTokenIds[0] ?? spId;
  const spLangId = seq.languageIds[0] ?? 0n;

  const firstStartSamples = placed.length > 0 ? Math.min(0, ...placed.map((p) => p.start)) : 0;
  const leadingSpSec = Math.max(0.05, seq.wordDurSec[0] ?? 0.15);
  const maxLeadingFrames = Math.max(1, Math.floor((MAX_LEAD_SEC + firstStartSamples / sampleRate) * frameHz));
  const leadingSpFrames = Math.max(1, Math.min(maxLeadingFrames, Math.round(leadingSpSec * frameHz)));
  const originSec = firstStartSamples / sampleRate - leadingSpFrames / frameHz;
  const leadSamples = Math.max(0, Math.round(-originSec * sampleRate));

  const minGapSamples = Math.round(sampleRate / frameHz);

  // Group placed phonemes by note in sequential order.
  const noteGroups: Placed[][] = [];
  for (const p of placed) {
    const last = noteGroups.at(-1);
    if (last && last[0].note === p.note) last.push(p);
    else noteGroups.push([p]);
  }

  const outTokens: string[] = [];
  const outTokenIds: bigint[] = [];
  const outVarIds: bigint[] = [];
  const outLangIds: bigint[] = [];
  const outSegEndSec: number[] = [];
  const outWordDiv: bigint[] = [];
  const outNoteMidi: number[] = [];
  const outNoteRest: number[] = [];

  const pushSp = (endSec: number, midi: number) => {
    outTokens.push(spToken);
    outTokenIds.push(spId);
    outVarIds.push(spVarId);
    outLangIds.push(spLangId);
    outSegEndSec.push(endSec);
    outWordDiv.push(1n);
    outNoteMidi.push(midi);
    outNoteRest.push(1);
  };

  // Leading SP: ends at firstStartSamples (exact frame boundary = leadingSpFrames).
  pushSp(firstStartSamples / sampleRate, notes[0]?.pitch ?? 60);

  for (let g = 0; g < noteGroups.length; g++) {
    const group = noteGroups[g];
    const nextGroup = noteGroups[g + 1];
    const note = notes[group[0].note];

    for (let k = 0; k < group.length; k++) {
      const p = group[k];
      const isLastInGroup = k === group.length - 1;
      let endSamples = p.end;
      if (isLastInGroup && nextGroup) {
        const gap = nextGroup[0].start - p.end;
        // Absorb sub-frame gaps (< 1 frame) into the preceding phoneme so no phantom SP is emitted.
        if (gap > 0 && gap < minGapSamples) {
          endSamples = nextGroup[0].start;
        }
      }
      outTokens.push(p.phoneme);
      outTokenIds.push(seq.tokenIds[p.tokenIdx]);
      outVarIds.push(seq.varianceTokenIds[p.tokenIdx]);
      outLangIds.push(seq.languageIds[p.tokenIdx]);
      outSegEndSec.push(endSamples / sampleRate);
    }
    outWordDiv.push(BigInt(group.length));
    outNoteMidi.push(note.pitch);
    outNoteRest.push(0);

    // Emit an inter-note SP only when a real >= 1-frame silence exists before the next note.
    if (nextGroup) {
      const gap = nextGroup[0].start - group.at(-1)!.end;
      if (gap >= minGapSamples) {
        pushSp(nextGroup[0].start / sampleRate, notes[nextGroup[0].note].pitch);
      }
    }
  }

  // Trailing SP pad.
  const lastEndSec = placed.length > 0 ? placed.at(-1)!.end / sampleRate : 0;
  pushSp(lastEndSec + TRAILING_PAD_SEC, notes.at(-1)?.pitch ?? 60);

  // Cumulative frame rounding: every phoneme end tracks targetEndFrame with zero cumulative drift.
  const tokenDurFrames = new BigInt64Array(outTokens.length);
  const tokenDurSec = new Float32Array(outTokens.length);
  let curFrame = 0;
  for (let i = 0; i < outTokens.length; i++) {
    const f =
      i === 0
        ? leadingSpFrames
        : Math.max(1, Math.round((outSegEndSec[i] - originSec) * frameHz) - curFrame);
    tokenDurFrames[i] = BigInt(f);
    tokenDurSec[i] = f / frameHz;
    curFrame += f;
  }
  const totalFrames = curFrame;

  // Sum tokenDurFrames per word so sum(wordDurFrames) === sum(tokenDurFrames) === totalFrames (required by pitch.onnx).
  const wordDurFrames = new BigInt64Array(outWordDiv.length);
  let tCursor = 0;
  for (let w = 0; w < outWordDiv.length; w++) {
    const div = Number(outWordDiv[w]);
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
    tokens: outTokens,
    tokenIds: BigInt64Array.from(outTokenIds),
    varianceTokenIds: BigInt64Array.from(outVarIds),
    languageIds: BigInt64Array.from(outLangIds),
    wordDiv: BigInt64Array.from(outWordDiv),
    noteMidi: Float32Array.from(outNoteMidi),
    noteRest: Uint8Array.from(outNoteRest),
    tokenDurSec,
    tokenDurFrames,
    wordDurFrames,
    totalFrames,
    leadSamples,
    originSec,
    phonemes,
  };
}
