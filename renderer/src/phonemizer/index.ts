/** Note-list phonemizer turning §31.16 RenderNote[] into DiffSinger word & phoneme sequences. */
import type { RenderNote } from "../types.ts";
import type { LoadedVoicebank } from "../voicebank.ts";
import { mapPhonemeToVocab, phonemizeJapaneseSyllable } from "./ja.ts";

export interface NotePhonemes {
  noteIndex: number;
  phonemes: string[];
  /** Number of leading consonants belonging to this note before its nucleus vowel. */
  consonantCount: number;
}

export interface PhraseSequence {
  /** Per-note phoneme breakdown (length === notes.length). */
  notePhonemes: NotePhonemes[];
  /** Full token list including leading/inter-note/trailing SP rests. */
  tokens: string[];
  /** Integer token IDs for acoustic ONNX `tokens` input. */
  tokenIds: BigInt64Array;
  /** Integer token IDs for dur/pitch/variance ONNX `tokens` input. */
  varianceTokenIds: BigInt64Array;
  /** Language IDs per token (`languages.json`, 0 for SP/AP/language-neutral tokens). */
  languageIds: BigInt64Array;
  /** Which note index each token belongs to, or -1 for SP/AP rests. */
  tokenNote: Int32Array;
  /** Index of the phoneme within its note (0..k-1), or -1 for rests. */
  tokenIndexInNote: Int32Array;
  /** OpenUtau word_div: number of phonemes per word/rest segment (OpenUtau [SP,C0],[V0,C1],... grouping for dsdur). */
  wordDiv: BigInt64Array;
  /** OpenUtau word_dur: duration of each word/rest segment in frames (cumulative rounded for dsdur). */
  wordDurFrames: BigInt64Array;
  /** OpenUtau ph_midi per token (matching word's note MIDI for dsdur). */
  phMidi: BigInt64Array;
  /** Note MIDI pitch per word/rest segment. */
  noteMidi: Float32Array;
  /** True for rest segments (SP/AP). */
  noteRest: Uint8Array;
  /** Duration of each word/rest segment in seconds. */
  wordDurSec: Float32Array;
  /** Start time of each word/rest segment in seconds from phrase start (may be negative for leading SP). */
  wordStartSec: Float32Array;
}

const DEFAULT_PAD_SEC = 0.5;

function langIdForToken(token: string, defaultLangId: number, languages: ReadonlyMap<string, number>): number {
  if (token === "SP" || token === "AP" || token === "cl" || token === "vf" || token === "wh" || token === "hh") {
    return 0;
  }
  const slash = token.indexOf("/");
  if (slash > 0) {
    const prefix = token.slice(0, slash).toLowerCase();
    return languages.get(prefix) ?? defaultLangId;
  }
  return defaultLangId;
}

export function buildPhraseSequence(
  notes: RenderNote[],
  sampleRate: number,
  frameHz: number,
  vb: LoadedVoicebank,
): PhraseSequence {
  const spToken = mapPhonemeToVocab("SP", vb.phonemeToId) ?? vb.idToPhoneme[0] ?? "SP";
  const spId = vb.phonemeToId.get(spToken) ?? 0;
  const spVarId = vb.variancePhonemeToId.get(spToken) ?? spId;
  const jaLangId = vb.languages.get("ja") ?? 0;

  const notePhonemes: NotePhonemes[] = [];
  let prevVowel = mapPhonemeToVocab("a", vb.phonemeToId) ?? "a";

  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const lyric = n.lyric;
    let phs: string[];
    if (lyric && lyric.index > 0) {
      phs = [prevVowel];
    } else {
      const text = lyric?.reading?.trim() || lyric?.surface?.trim() || "a";
      phs = phonemizeJapaneseSyllable(text, prevVowel, vb.dictionary, vb.phonemeToId);
    }
    // OpenUtau DiffSingerBasePhonemizer.ProcessWord:
    // Nucleus vowel starts the note's timespan, except in Consonant-Glide-Vowel (e.g. k-y-a),
    // where the glide phoneme is the first phoneme inside the note's timespan.
    const isVowel = phs.map((p) => {
      const bare = p.includes("/") ? p.split("/").at(-1)! : p;
      return vb.vowels.has(p) || vb.vowels.has(bare);
    });
    const isGlide = phs.map((p) => {
      const bare = p.includes("/") ? p.split("/").at(-1)! : p;
      return vb.glides.has(p) || vb.glides.has(bare);
    });
    let consonantCount = 0;
    const firstVowel = isVowel.indexOf(true);
    if (firstVowel > 0) {
      if (firstVowel >= 2 && isGlide[firstVowel - 1] && !isVowel[firstVowel - 2]) {
        consonantCount = firstVowel - 1;
      } else {
        consonantCount = firstVowel;
      }
    }
    const lastBare = phs.at(-1) ?? "a";
    const lastCore = lastBare.includes("/") ? lastBare.split("/").at(-1)! : lastBare;
    if (vb.vowels.has(lastCore)) prevVowel = lastBare;
    notePhonemes.push({ noteIndex: i, phonemes: phs, consonantCount });
  }

  interface DurWord {
    tokens: string[];
    tokenNote: number[];
    tokenIndex: number[];
    startSec: number;
    endSec: number;
    midi: number;
    rest: boolean;
  }

  // OpenUtau DiffSinger dsdur grouping (DiffSingerBasePhonemizer.ProcessWord):
  // Leading consonants of note i attach to the previous word ([SP, C0], [V0, C1], [V1, C2], ...),
  // so every non-rest word starts on the note's vowel onset and spans to the next note's onset (or rest).
  const words: DurWord[] = [];
  if (notes.length > 0) {
    const firstStartSec = notes[0].start / sampleRate;
    words.push({
      tokens: [spToken],
      tokenNote: [-1],
      tokenIndex: [-1],
      startSec: firstStartSec - DEFAULT_PAD_SEC,
      endSec: firstStartSec,
      midi: notes[0].pitch,
      rest: true,
    });
  }

  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const startSec = n.start / sampleRate;
    const endSec = Math.max(startSec + 1 / frameHz, n.end / sampleRate);
    const { phonemes: phs, consonantCount } = notePhonemes[i];

    // If there was a rest gap after the previous note, create a rest word before note i so note i's consonants attach to it.
    if (i > 0) {
      const prev = words[words.length - 1];
      const gap = startSec - prev.endSec;
      if (gap > 0.015) {
        words.push({
          tokens: [spToken],
          tokenNote: [-1],
          tokenIndex: [-1],
          startSec: prev.endSec,
          endSec: startSec,
          midi: n.pitch,
          rest: true,
        });
      } else {
        // Contiguous notes: previous word spans seamlessly up to this note's vowel onset.
        prev.endSec = Math.max(prev.startSec + 1 / frameHz, startSec);
      }
    }

    // Attach note i's leading consonants to the preceding word (leading SP, previous vowel word, or inter-note SP).
    const prevWord = words[words.length - 1];
    for (let k = 0; k < consonantCount; k++) {
      prevWord.tokens.push(phs[k]);
      prevWord.tokenNote.push(i);
      prevWord.tokenIndex.push(k);
    }

    // Create note i's own word starting with its nucleus vowel(s).
    const vowelTokens: string[] = [];
    const vowelNotes: number[] = [];
    const vowelIdx: number[] = [];
    for (let k = consonantCount; k < phs.length; k++) {
      vowelTokens.push(phs[k]);
      vowelNotes.push(i);
      vowelIdx.push(k);
    }
    words.push({
      tokens: vowelTokens,
      tokenNote: vowelNotes,
      tokenIndex: vowelIdx,
      startSec,
      endSec,
      midi: n.pitch,
      rest: false,
    });
  }

  // Note: OpenUtau DiffSingerBasePhonemizer does NOT include a trailing SP in dsdur inputs;
  // trailing SP padding is added after duration prediction in resolveTiming (matching PaddedSegments).

  const tokens: string[] = [];
  const tokenNoteList: number[] = [];
  const tokenIndexList: number[] = [];
  const phMidiList: bigint[] = [];
  const wordDivList: number[] = [];
  const wordDurSecList: number[] = [];
  const wordStartSecList: number[] = [];
  const noteMidiList: number[] = [];
  const noteRestList: number[] = [];

  for (const w of words) {
    const durSec = Math.max(1 / frameHz, w.endSec - w.startSec);
    for (let k = 0; k < w.tokens.length; k++) {
      tokens.push(w.tokens[k]);
      tokenNoteList.push(w.tokenNote[k]);
      tokenIndexList.push(w.tokenIndex[k]);
      phMidiList.push(BigInt(Math.round(w.midi)));
    }
    wordDivList.push(w.tokens.length);
    wordDurSecList.push(durSec);
    wordStartSecList.push(w.startSec);
    noteMidiList.push(w.midi);
    noteRestList.push(w.rest ? 1 : 0);
  }

  const tokenIds = new BigInt64Array(tokens.length);
  const varianceTokenIds = new BigInt64Array(tokens.length);
  const languageIds = new BigInt64Array(tokens.length);
  for (let i = 0; i < tokens.length; i++) {
    tokenIds[i] = BigInt(vb.phonemeToId.get(tokens[i]) ?? spId);
    varianceTokenIds[i] = BigInt(vb.variancePhonemeToId.get(tokens[i]) ?? spVarId);
    languageIds[i] = BigInt(langIdForToken(tokens[i], jaLangId, vb.languages));
  }

  // OpenUtau DurationsMsToFrames cumulative rounding so word_dur budgets match training data.
  const wordDurFrames = new BigInt64Array(wordDurSecList.length);
  let cumSec = 0;
  let prevCumFrames = 0;
  for (let i = 0; i < wordDurSecList.length; i++) {
    cumSec += wordDurSecList[i];
    const nextCumFrames = Math.max(prevCumFrames + 1, Math.round(cumSec * frameHz));
    wordDurFrames[i] = BigInt(nextCumFrames - prevCumFrames);
    prevCumFrames = nextCumFrames;
  }

  return {
    notePhonemes,
    tokens,
    tokenIds,
    varianceTokenIds,
    languageIds,
    tokenNote: Int32Array.from(tokenNoteList),
    tokenIndexInNote: Int32Array.from(tokenIndexList),
    wordDiv: BigInt64Array.from(wordDivList.map(BigInt)),
    wordDurFrames,
    phMidi: BigInt64Array.from(phMidiList),
    noteMidi: Float32Array.from(noteMidiList),
    noteRest: Uint8Array.from(noteRestList),
    wordDurSec: Float32Array.from(wordDurSecList),
    wordStartSec: Float32Array.from(wordStartSecList),
  };
}
