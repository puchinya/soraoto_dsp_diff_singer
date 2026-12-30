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
  /** OpenUtau word_div: number of phonemes per word/rest segment. */
  wordDiv: BigInt64Array;
  /** OpenUtau word_dur: duration of each word/rest segment in frames. */
  wordDurFrames: BigInt64Array;
  /** Note MIDI pitch per word/rest segment. */
  noteMidi: Float32Array;
  /** True for rest segments (SP/AP). */
  noteRest: Uint8Array;
  /** Duration of each word/rest segment in seconds. */
  wordDurSec: Float32Array;
  /** Start time of each word/rest segment in seconds from phrase start (may be negative for leading SP). */
  wordStartSec: Float32Array;
}

const DEFAULT_PAD_SEC = 0.15;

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
    let consonantCount = 0;
    for (let k = 0; k < phs.length - 1; k++) {
      const bare = phs[k].includes("/") ? phs[k].split("/").at(-1)! : phs[k];
      if (!vb.vowels.has(bare)) consonantCount++;
    }
    const lastBare = phs.at(-1) ?? "a";
    const lastCore = lastBare.includes("/") ? lastBare.split("/").at(-1)! : lastBare;
    if (vb.vowels.has(lastCore)) prevVowel = lastBare;
    notePhonemes.push({ noteIndex: i, phonemes: phs, consonantCount });
  }

  const tokens: string[] = [];
  const tokenNoteList: number[] = [];
  const tokenIndexList: number[] = [];
  const wordDivList: number[] = [];
  const wordDurSecList: number[] = [];
  const wordStartSecList: number[] = [];
  const noteMidiList: number[] = [];
  const noteRestList: number[] = [];

  const pushRest = (startSec: number, durSec: number, midi: number) => {
    const d = Math.max(1 / frameHz, durSec);
    tokens.push(spToken);
    tokenNoteList.push(-1);
    tokenIndexList.push(-1);
    wordDivList.push(1);
    wordDurSecList.push(d);
    wordStartSecList.push(startSec);
    noteMidiList.push(midi);
    noteRestList.push(1);
  };

  if (notes.length > 0) {
    pushRest(-DEFAULT_PAD_SEC, DEFAULT_PAD_SEC, notes[0].pitch);
  }

  let cursorSec = 0;
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const startSec = n.start / sampleRate;
    const endSec = Math.max(startSec + 1 / frameHz, n.end / sampleRate);
    const gap = startSec - cursorSec;
    if (i > 0 && gap > 0.015) {
      pushRest(cursorSec, gap, n.pitch);
    }
    const effectiveStart = i > 0 && gap <= 0.015 ? cursorSec : startSec;
    const durSec = Math.max(1 / frameHz, endSec - effectiveStart);
    const phs = notePhonemes[i].phonemes;
    for (let k = 0; k < phs.length; k++) {
      tokens.push(phs[k]);
      tokenNoteList.push(i);
      tokenIndexList.push(k);
    }
    wordDivList.push(phs.length);
    wordDurSecList.push(durSec);
    wordStartSecList.push(effectiveStart);
    noteMidiList.push(n.pitch);
    noteRestList.push(0);
    cursorSec = effectiveStart + durSec;
  }

  if (notes.length > 0) {
    pushRest(cursorSec, DEFAULT_PAD_SEC, notes.at(-1)!.pitch);
  }

  const tokenIds = new BigInt64Array(tokens.length);
  const varianceTokenIds = new BigInt64Array(tokens.length);
  const languageIds = new BigInt64Array(tokens.length);
  for (let i = 0; i < tokens.length; i++) {
    tokenIds[i] = BigInt(vb.phonemeToId.get(tokens[i]) ?? spId);
    varianceTokenIds[i] = BigInt(vb.variancePhonemeToId.get(tokens[i]) ?? spVarId);
    languageIds[i] = BigInt(langIdForToken(tokens[i], jaLangId, vb.languages));
  }

  const wordDurFrames = new BigInt64Array(wordDurSecList.length);
  for (let i = 0; i < wordDurSecList.length; i++) {
    wordDurFrames[i] = BigInt(Math.max(1, Math.round(wordDurSecList[i] * frameHz)));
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
    noteMidi: Float32Array.from(noteMidiList),
    noteRest: Uint8Array.from(noteRestList),
    wordDurSec: Float32Array.from(wordDurSecList),
    wordStartSec: Float32Array.from(wordStartSecList),
  };
}
