/** Phoneme timing & §31.16 phoneme_offsets resolution.
 *  Strictly enforces ordering, minimum duration, SP pruning on contiguous/overlapped transitions,
 *  cumulative frame rounding (zero drift), and bounds checked by soraoto_dsl `phonemesOf`. */
import { endFrame, sameChord, type PhraseSequence } from "../phonemizer/index.ts";
import type { Phoneme, RenderNote } from "../types.ts";

export interface ResolvedTiming {
  /** Final active tokens after pruning collapsed inter-note SP rests. */
  tokens: string[];
  /** Final word_div matching OpenUtau PaddedWordDivAndDur ([SP, C0], [V0, C1], ..., [SP]). */
  wordDiv: BigInt64Array;
  /** Final word_dur per active word in vocoder frames; sum(wordDurFrames) === totalFrames. */
  wordDurFrames: BigInt64Array;
  /** OpenUtau PaddedNoteTimeline note_dur for pitch.onnx; sum(noteDurFrames) === totalFrames. */
  noteDurFrames: BigInt64Array;
  /** OpenUtau PaddedNoteTimeline note_midi for pitch.onnx. */
  noteMidi: Float32Array;
  /** OpenUtau PaddedNoteTimeline note_rest flag for pitch.onnx. */
  noteRest: Uint8Array;
  /** Adjusted phoneme duration per active token in seconds. */
  tokenDurSec: Float32Array;
  /** Adjusted phoneme duration per active token in vocoder frames (integer >= 1). */
  tokenDurFrames: BigInt64Array;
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
// OpenUtau DiffSingerUtils.headFrames / tailFrames = 8 frames (~93 ms at 44.1 kHz / hop 512).
const HEAD_FRAMES = 8;
const TAIL_FRAMES = 8;

/** Token durations for a voicebank without a duration model: consonants and glides are short, vowels share the rest. */
export function defaultTokenDurations(seq: PhraseSequence): Float32Array {
  const out = new Float32Array(seq.tokens.length);
  let tok = 0;
  for (let w = 0; w < seq.wordDiv.length; w++) {
    const div = Number(seq.wordDiv[w]);
    const dur = seq.wordDurSec[w] || 1; // a word without time of its own is stretched to its note by resolveTiming
    const short = Array.from({ length: div }, (_, k) => {
      const note = seq.tokenNote[tok + k];
      return note >= 0 && !seq.notePhonemes[note].vowels[seq.tokenIndexInNote[tok + k]];
    });
    const count = short.filter(Boolean).length;
    const each = seq.noteRest[w] ? DEFAULT_CONSONANT_SEC : Math.min(DEFAULT_CONSONANT_SEC, (dur * 0.6) / Math.max(1, count));
    const rest = (dur - each * count) / Math.max(1, div - count);
    for (let k = 0; k < div; k++) out[tok + k] = short[k] ? each : rest;
    tok += div;
  }
  return out;
}

/** Durations in seconds from the frames that dur.onnx predicts (OpenUtau DiffSingerBasePhonemizer.ProcessPart).
 *  The consonants after a rest keep their predicted length. Every other word, which runs from the onset of a note to that
 *  of the next one, is stretched as a whole to fill its time. The word of a note that starts together with the next one has no time, so it stays as predicted. */
export function alignPredictedDurations(seq: PhraseSequence, frames: ArrayLike<number>, frameHz: number): Float32Array {
  if (frames.length !== seq.tokens.length) {
    throw new Error(
      `The duration model returned ${frames.length} durations for ${seq.tokens.length} phonemes. Check that the \`dur\` and \`linguistic\` models in dsdur/dsconfig.yaml belong together.`,
    );
  }
  const out = Float32Array.from(frames, (f) => (f > 0 && Number.isFinite(f) ? f / frameHz : 0));
  let tok = 0;
  for (let w = 0; w < seq.wordDiv.length; w++) {
    const word = out.subarray(tok, tok + Number(seq.wordDiv[w]));
    tok += word.length;
    if (seq.noteRest[w] || seq.wordDurSec[w] <= 0) continue;
    const sum = word.reduce((a, b) => a + b, 0);
    for (let k = 0; k < word.length; k++) word[k] = (sum > 0 ? word[k] / sum : 1 / word.length) * seq.wordDurSec[w];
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
  const tokensByNote: number[][] = Array.from({ length: notes.length }, () => []);
  for (let t = 0; t < seq.tokens.length; t++) {
    const nIdx = seq.tokenNote[t];
    if (nIdx >= 0 && nIdx < notes.length) tokensByNote[nIdx].push(t);
  }

  const placed: Placed[] = [];
  for (let noteIdx = 0; noteIdx < notes.length; noteIdx++) {
    const note = notes[noteIdx];
    const tokenIndices = tokensByNote[noteIdx];
    const div = tokenIndices.length;
    if (div === 0) continue;
    // The notes that only prolong this one, and the next one that sings.
    let next = noteIdx + 1;
    let noteEnd = note.end;
    for (; next < notes.length && tokensByNote[next].length === 0; next++) noteEnd = Math.max(noteEnd, notes[next].end);
    const consCount = seq.notePhonemes[noteIdx].consonantCount;
    // Consonants precede the note's nominal start. The other phonemes follow it with their own durations.
    // The other notes of a chord have no phonemes of their own, so their offsets count here too.
    const offsets = notes.slice(noteIdx, next).flatMap((n) => (sameChord(note, n) ? n.phonemes : []));
    // A lyric that cannot be read has no phoneme to move.
    const unread = seq.notePhonemes[noteIdx].unrecognized !== undefined;
    const by = (i: number) => (unread ? 0 : (offsets.find((p) => p.index === i)?.offset ?? 0));
    const durs = tokenIndices.map((t) => predictedDurSec[t] * sampleRate);
    const sum = (from: number, to: number) => durs.slice(from, to).reduce((a, b) => a + b, 0);
    // The word of a note that starts together with the next one has no time of its own: fill the note instead.
    const together = notes[next]?.start === note.start;
    const scale = together ? (noteEnd - note.start) / Math.max(1e-6, sum(consCount, div)) : 1;
    let pos = note.start - sum(0, consCount);
    for (let k = 0; k < div; k++) {
      if (k === consCount) pos = note.start;
      const baseStart = Math.round(pos);
      pos += durs[k] * (k < consCount ? 1 : scale);
      const baseEnd = k === div - 1 ? Math.max(baseStart + 1, noteEnd) : Math.round(pos);
      placed.push({
        tokenIdx: tokenIndices[k],
        note: noteIdx,
        index: k,
        phoneme: seq.tokens[tokenIndices[k]],
        baseStart: Math.max(minSample, Math.min(maxSample - 1, baseStart)),
        baseEnd: Math.max(minSample + 1, Math.min(maxSample, Math.max(baseStart + 1, baseEnd))),
        start: 0,
        end: 0,
        offset: by(k),
        afterOffset: by(div),
      });
    }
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

  const firstStartSamples = placed.length > 0 ? Math.min(0, ...placed.map((p) => p.start)) : 0;
  const maxLeadingFrames = Math.max(1, Math.floor((MAX_LEAD_SEC + firstStartSamples / sampleRate) * frameHz));
  const leadingSpFrames = Math.max(1, Math.min(maxLeadingFrames, HEAD_FRAMES));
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
  const outSegEndSec: number[] = [];
  const outIsWordStart: boolean[] = [];

  const pushSp = (endSec: number) => {
    outTokens.push(spToken);
    outSegEndSec.push(endSec);
    outIsWordStart.push(true);
  };

  // Leading SP: ends at firstStartSamples (exact frame boundary = leadingSpFrames).
  pushSp(firstStartSamples / sampleRate);

  for (let g = 0; g < noteGroups.length; g++) {
    const group = noteGroups[g];
    const nextGroup = noteGroups[g + 1];
    const consCount = seq.notePhonemes[group[0].note].consonantCount;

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
      outSegEndSec.push(endSamples / sampleRate);
      // OpenUtau PaddedWordDivAndDur: nucleus vowel starts a word; leading consonants belong to the preceding word.
      outIsWordStart.push(p.index >= consCount);
    }

    // Emit an inter-note SP only when a real >= 1-frame silence exists before the next note.
    if (nextGroup) {
      const gap = nextGroup[0].start - group.at(-1)!.end;
      if (gap >= minGapSamples) {
        pushSp(nextGroup[0].start / sampleRate);
      }
    }
  }

  // Trailing SP pad (OpenUtau tailFrames = 8).
  const lastEndSec = placed.length > 0 ? placed.at(-1)!.end / sampleRate : 0;
  pushSp(lastEndSec + TAIL_FRAMES / frameHz);

  // Cumulative frame rounding: every phoneme end tracks targetEndFrame with zero cumulative drift.
  const tokenDurFrames = new BigInt64Array(outTokens.length);
  const tokenDurSec = new Float32Array(outTokens.length);
  let curFrame = 0;
  for (let i = 0; i < outTokens.length; i++) {
    const f =
      i === 0
        ? leadingSpFrames
        : Math.max(1, endFrame((outSegEndSec[i] - originSec) * frameHz) - curFrame);
    tokenDurFrames[i] = BigInt(f);
    tokenDurSec[i] = f / frameHz;
    curFrame += f;
  }
  const totalFrames = curFrame;

  // Build OpenUtau PaddedWordDivAndDur ([SP, C0], [V0, C1], ..., [SP]) with sum(wordDurFrames) === totalFrames.
  const outWordDiv: bigint[] = [];
  const outWordDur: bigint[] = [];
  for (let i = 0; i < outTokens.length; i++) {
    if (i === 0 || outIsWordStart[i]) {
      outWordDiv.push(1n);
      outWordDur.push(tokenDurFrames[i]);
    } else {
      outWordDiv[outWordDiv.length - 1] += 1n;
      outWordDur[outWordDur.length - 1] += tokenDurFrames[i];
    }
  }
  const wordDurFrames = BigInt64Array.from(outWordDur);

  // Build OpenUtau PaddedNoteTimeline for pitch.onnx: aligned to musical note boundaries (vowel onsets),
  // NOT consonant pre-utterances, with sum(noteDurFrames) === totalFrames.
  interface NoteTimelineSeg {
    endSec: number;
    midi: number;
    rest: number;
  }
  const totalEndSec = originSec + totalFrames / frameHz;
  const rawNoteSegs: NoteTimelineSeg[] = [];
  if (notes.length > 0) {
    const firstNoteStartSec = notes[0].start / sampleRate;
    if (firstNoteStartSec > originSec + 0.5 / frameHz) {
      rawNoteSegs.push({ endSec: firstNoteStartSec, midi: notes[0].pitch, rest: 1 });
    }
    let prevEndSec = Math.max(originSec, firstNoteStartSec);
    let rest = 1;
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const { phonemes, vowels } = seq.notePhonemes[i];
      const held = i > 0 && phonemes.length === 0;
      if (held && n.end / sampleRate <= prevEndSec) continue; // a note of the same chord
      // A note without a voiced vowel is a rest, and so are the notes that prolong it.
      if (!held) rest = phonemes.some((p, k) => vowels[k] && p !== "SP" && p !== "AP") ? 0 : 1;
      const nStartSec = Math.max(prevEndSec, n.start / sampleRate);
      // A held vowel goes on over a gap before the note that prolongs it.
      if (held) rawNoteSegs.at(-1)!.endSec = prevEndSec = nStartSec;
      const nEndSec = Math.max(nStartSec + 1 / frameHz, n.end / sampleRate);
      if (nStartSec - prevEndSec >= 1 / frameHz) {
        rawNoteSegs.push({ endSec: nStartSec, midi: n.pitch, rest: 1 });
      }
      rawNoteSegs.push({ endSec: nEndSec, midi: n.pitch, rest });
      prevEndSec = nEndSec;
    }
    if (totalEndSec > prevEndSec + 0.5 / frameHz) {
      rawNoteSegs.push({ endSec: totalEndSec, midi: notes.at(-1)!.pitch, rest: 1 });
    }
  } else {
    rawNoteSegs.push({ endSec: totalEndSec, midi: 60, rest: 1 });
  }

  // Quantize note timeline segments cumulatively to sum to totalFrames exactly.
  const noteDurList: bigint[] = [];
  const noteMidiList: number[] = [];
  const noteRestList: number[] = [];
  let noteCurFrame = 0;
  for (let i = 0; i < rawNoteSegs.length; i++) {
    const seg = rawNoteSegs[i];
    const isLast = i === rawNoteSegs.length - 1;
    const targetFrame = isLast
      ? totalFrames
      : Math.min(totalFrames, Math.max(noteCurFrame, endFrame((seg.endSec - originSec) * frameHz)));
    const f = targetFrame - noteCurFrame;
    if (f <= 0) continue;
    noteDurList.push(BigInt(f));
    noteMidiList.push(seg.midi);
    noteRestList.push(seg.rest);
    noteCurFrame = targetFrame;
  }
  if (noteDurList.length === 0) {
    noteDurList.push(BigInt(totalFrames));
    noteMidiList.push(notes[0]?.pitch ?? 60);
    noteRestList.push(1);
  } else if (noteCurFrame < totalFrames) {
    noteDurList[noteDurList.length - 1] += BigInt(totalFrames - noteCurFrame);
  }

  // OpenUtau DiffSingerUtils.PaddedNoteTimeline: fill rest groups with nearest non-rest note MIDI.
  if (noteRestList.every((r) => r === 1)) {
    noteMidiList.fill(60);
  } else {
    for (let i = 0; i < noteRestList.length; i++) {
      if (!noteRestList[i]) continue;
      let j = i + 1;
      while (j < noteRestList.length && noteRestList[j]) j++;
      if (i === 0) {
        for (let k = 0; k < j; k++) noteMidiList[k] = noteMidiList[j];
      } else if (j === noteRestList.length) {
        for (let k = i; k < j; k++) noteMidiList[k] = noteMidiList[i - 1];
      } else {
        const mid = Math.floor((i + j + 1) / 2);
        for (let k = i; k < mid; k++) noteMidiList[k] = noteMidiList[i - 1];
        for (let k = mid; k < j; k++) noteMidiList[k] = noteMidiList[j];
      }
      i = j;
    }
  }

  const phonemes: Phoneme[] = placed.map((p) => ({
    note: p.note,
    index: p.index,
    phoneme: seq.notePhonemes[p.note].unrecognized ?? p.phoneme,
    start: p.start,
    end: p.end,
    base_start: p.baseStart,
    base_end: p.baseEnd,
    // A lyric that cannot be read does not fail the phrase (§31.16).
    ...(seq.notePhonemes[p.note].unrecognized !== undefined && { unread: true as const }),
  }));

  return {
    tokens: outTokens,
    wordDiv: BigInt64Array.from(outWordDiv),
    wordDurFrames,
    noteDurFrames: BigInt64Array.from(noteDurList),
    noteMidi: Float32Array.from(noteMidiList),
    noteRest: Uint8Array.from(noteRestList),
    tokenDurSec,
    tokenDurFrames,
    totalFrames,
    leadSamples,
    originSec,
    phonemes,
  };
}
