/** Note-list phonemizer turning §31.16 RenderNote[] into OpenUtau DiffSinger word & phoneme sequences.
 *  Supports Japanese + multilingual voicebank dictionaries (dsdict-<lang>.yaml / dictionary-<lang>.txt),
 *  script auto-detection, OpenUtau slurs (+~, +*), AP/SP/raw phoneme tokens, and C-G-V glide onset. */
import type { RenderLyric, RenderNote } from "../types.ts";
import { symbolKind, type LoadedVoicebank, type PhonemeDictionary } from "../voicebank.ts";
import { findPhoneme, mapPhonemeToVocab, phonemizeJapaneseSyllable } from "./ja.ts";

export interface NotePhonemes {
  noteIndex: number;
  phonemes: string[];
  /** Whether each phoneme is a vowel. */
  vowels: boolean[];
  /** Number of leading consonants belonging to this note before its nucleus vowel (or C-G-V glide). */
  consonantCount: number;
  /** Resolved ISO 639-1 language tag for this note (e.g. "ja", "en", "zh", "ko"). */
  lang: string;
}

export interface PhraseSequence {
  /** Per-note phoneme breakdown (length === notes.length). */
  notePhonemes: NotePhonemes[];
  /** Full token list including leading/inter-note SP rests (no trailing SP for OpenUtau dsdur). */
  tokens: string[];
  /** Which note index each token belongs to, or -1 for SP/AP rests. */
  tokenNote: Int32Array;
  /** Index of the phoneme within its note (0..k-1), or -1 for rests. */
  tokenIndexInNote: Int32Array;
  /** OpenUtau word_div: number of phonemes per word/rest segment ([SP,C0],[V0,C1],... grouping for dsdur). */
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

/** Frame at which a time ends, given in frames (OpenUtau DiffSingerUtils.DurationsMsToFrames: Math.Round(frames + 0.5),
 *  which rounds halves to even). The models were trained with this rounding. */
export function endFrame(frames: number): number {
  const x = Math.round(frames * 1e6) / 1e6 + 0.5; // without the error of the calculation, which would break ties
  return x % 1 === 0.5 ? 2 * Math.round(x / 2) : Math.round(x);
}

/** Minimal English OOV grapheme-to-ARPAbet fallback when a word is absent from dsdict-en. */
const EN_G2P_RULES: [RegExp, string[]][] = [
  [/^tion/, ["sh", "ax", "n"]],
  [/^ch/, ["ch"]],
  [/^sh/, ["sh"]],
  [/^th/, ["th"]],
  [/^ph/, ["f"]],
  [/^ng/, ["ng"]],
  [/^qu/, ["k", "w"]],
  [/^ee|^ea/, ["iy"]],
  [/^oo/, ["uw"]],
  [/^ai|^ay/, ["ey"]],
  [/^oi|^oy/, ["oy"]],
  [/^ou|^ow/, ["aw"]],
  [/^au|^aw/, ["ao"]],
  [/^ar/, ["aa", "r"]],
  [/^er|^ir|^ur/, ["er"]],
  [/^or/, ["ao", "r"]],
  [/^a/, ["ae"]],
  [/^e/, ["eh"]],
  [/^i/, ["ih"]],
  [/^o/, ["aa"]],
  [/^u/, ["ah"]],
  [/^y/, ["y"]],
  [/^c(?=[eiy])/, ["s"]],
  [/^c/, ["k"]],
  [/^x/, ["k", "s"]],
  [/^([bdfghjklmnprstvwz])/, ["$1"]],
];

/** English phoneme as the voicebank writes it, whose letter case may differ from the built-in rules. */
function findEnglishPhoneme(ph: string, vocab: ReadonlyMap<string, number>): string | null {
  return findPhoneme(ph, vocab, "en") ?? findPhoneme(ph.toLowerCase(), vocab, "en") ?? findPhoneme(ph.toUpperCase(), vocab, "en");
}

function stripPunctuation(text: string): string {
  return text.replace(/[、。.,!?！？「」『』()（）"“”]+/g, "").trim();
}

function findEntry(dictionary: PhonemeDictionary | undefined, nfc: string): string[] | undefined {
  const stripped = stripPunctuation(nfc);
  return dictionary?.entries.get(nfc) ?? dictionary?.entries.get(stripped) ?? dictionary?.entries.get(stripped.toLowerCase());
}

/** Text of a lyric that tells its language, and its primary language tag, or "" if the host does not know it ("und"). */
function languageHints(lyric: RenderLyric | undefined): { text: string; tag: string } {
  const text = stripPunctuation((lyric?.reading?.trim() || lyric?.surface?.trim() || "").normalize("NFC"));
  const tag = lyric?.language?.trim().toLowerCase().split(/[-_]/)[0] ?? "";
  return { text, tag: tag === "und" || tag === "auto" ? "" : tag };
}

/** Resolves the target ISO 639-1 language tag for a note from forced language, lyric tag, and script. */
export function resolveNoteLanguage(
  lyric: RenderLyric | undefined,
  forcedLang: string,
  vb: LoadedVoicebank,
): string {
  const forced = forcedLang.trim().toLowerCase();
  if (forced && forced !== "auto") return forced;

  const { text, tag } = languageHints(lyric);
  // Check explicit lyric.language primary tag (e.g. "en-US" -> "en", "zh-CN" -> "zh"),
  // unless text is Japanese kana (overrides default host tag when kana is entered).
  const hasKana = /[\u3040-\u30ff]/.test(text);
  const hasHangul = /[\uac00-\ud7af\u1100-\u11ff]/.test(text);
  const hasCyrillic = /[\u0400-\u04ff]/.test(text);
  const hasArabic = /[\u0600-\u06ff]/.test(text);
  const hasThai = /[\u0e00-\u0e7f]/.test(text);
  const hasCjk = /[\u4e00-\u9fff]/.test(text);

  if (hasKana) return "ja";
  if (hasHangul) return "ko";
  if (hasCyrillic) return "ru";
  if (hasArabic) return "ar";
  if (hasThai) return "th";

  // Every language can use the untagged dictionary, so with one the tag always counts.
  if (tag && (vb.dictPathByLang.has(tag) || vb.dictPathByLang.has("default") || vb.vocabs.dur.languages.has(tag) || tag === "ja")) {
    // If host defaulted language to "ja" while the user typed an English word present in dsdict-en, prefer "en".
    if (tag === "ja" && /^[a-zA-Z'’-]+$/.test(text) && vb.dictPathByLang.has("en")) {
      const word = text.toLowerCase();
      if (vb.dictionariesByLang.get("en")?.entries.has(word) && !vb.dictionariesByLang.get("ja")?.entries.has(word)) {
        return "en";
      }
    }
    return tag;
  }

  if (hasCjk && vb.dictPathByLang.has("zh")) return "zh";
  if (/^[a-zA-Z'’-]+$/.test(text) && vb.dictPathByLang.has("en")) return "en";
  // Nothing tells the language: a word that only the untagged dictionary has is read with that one.
  const has = (lang: string) => findEntry(vb.dictionariesByLang.get(lang), text) !== undefined;
  return has("default") && !has("ja") ? "default" : "ja";
}

/** Lazily loads all voicebank language dictionaries required by `notes` before synchronous sequence building. */
export async function preparePhraseLanguages(
  notes: RenderNote[],
  forcedLang: string,
  vb: LoadedVoicebank,
): Promise<void> {
  const needed = new Set<string>();
  const forced = forcedLang.trim().toLowerCase();
  if (forced && forced !== "auto") {
    needed.add(forced);
  } else {
    for (const n of notes) {
      const { text, tag } = languageHints(n.lyric);
      if (tag && vb.dictPathByLang.has(tag)) needed.add(tag);
      if (/^[a-zA-Z'’-]+$/.test(text) && vb.dictPathByLang.has("en")) needed.add("en");
      if (/[\uac00-\ud7af\u1100-\u11ff]/.test(text) && vb.dictPathByLang.has("ko")) needed.add("ko");
      if (/[\u4e00-\u9fff]/.test(text) && vb.dictPathByLang.has("zh")) needed.add("zh");
      if (/[\u0400-\u04ff]/.test(text) && vb.dictPathByLang.has("ru")) needed.add("ru");
      if (/[\u0600-\u06ff]/.test(text) && vb.dictPathByLang.has("ar")) needed.add("ar");
      if (/[\u0e00-\u0e7f]/.test(text) && vb.dictPathByLang.has("th")) needed.add("th");
    }
  }
  await Promise.all([...needed].map((lang) => vb.ensureLanguageLoaded(lang)));
}

function phonemizeEnglishOov(word: string, vocab: ReadonlyMap<string, number>): string[] {
  let s = word.toLowerCase().replace(/[^a-z]/g, "");
  if (s.length > 2 && s.endsWith("e") && !/[aeiou]e$/.test(s)) s = s.slice(0, -1);
  const raw: string[] = [];
  while (s.length > 0) {
    let matched = false;
    for (const [re, out] of EN_G2P_RULES) {
      const m = re.exec(s);
      if (m) {
        for (const p of out) raw.push(p === "$1" ? m[1] : p);
        s = s.slice(m[0].length);
        matched = true;
        break;
      }
    }
    if (!matched) s = s.slice(1);
  }
  return raw
    .map((p) => findEnglishPhoneme(p, vocab) ?? mapPhonemeToVocab(p, vocab))
    .filter((p): p is string => p !== null);
}

function dictionaryFor(vb: LoadedVoicebank, lang: string): PhonemeDictionary {
  return vb.dictionariesByLang.get(lang) ?? vb.dictionariesByLang.get("default") ?? { entries: new Map(), symbols: new Map() };
}

function phonemizeForLanguage(
  rawText: string,
  lang: string,
  prevVowel: string,
  vb: LoadedVoicebank,
): string[] {
  const nfc = rawText.normalize("NFC").trim();
  const vocab = vb.vocabs.dur.phonemeToId;

  // OpenUtau slur / melisma markers (+~, +*, +, -, ー)
  if (!nfc || nfc === "+~" || nfc === "+*" || nfc === "+" || nfc === "-" || nfc === "ー" || nfc === "_") {
    return [prevVowel];
  }
  // OpenUtau explicit breath / silence tokens
  if (nfc === "AP" || nfc === "br" || nfc === "breath" || nfc === ".br") {
    const ap = mapPhonemeToVocab("AP", vocab) ?? mapPhonemeToVocab("SP", vocab);
    return ap ? [ap] : [prevVowel];
  }
  if (nfc === "SP" || nfc === "R" || nfc === ".sil") {
    const sp = mapPhonemeToVocab("SP", vocab);
    return sp ? [sp] : [prevVowel];
  }
  // The dictionary of the language, or the untagged one if the language has none. They are never merged (OpenUtau LoadG2p).
  const dictionary = dictionaryFor(vb, lang);
  const { entries } = dictionary;
  const stripped = stripPunctuation(nfc);
  const dictHit = findEntry(dictionary, nfc);

  if (dictHit) {
    // Like OpenUtau, phonemes that the duration model does not know are left out, not replaced by similar ones,
    // and a word without any other is silent.
    const mapped = dictHit
      .map((p) => findPhoneme(p, vocab, lang))
      .filter((p): p is string => p !== null);
    return mapped.length > 0 ? mapped : ["SP"];
  }

  // Like OpenUtau, a lyric that is phonemes itself, with or without the language prefix, counts only when the dictionary
  // does not have it.
  const direct = nfc.split(/\s+/).map((p) => findPhoneme(p, vocab, lang));
  if (direct.every((p): p is string => p !== null)) return direct;

  if (lang === "ja") {
    return phonemizeJapaneseSyllable(nfc, prevVowel, entries, vocab);
  }
  if (lang === "en") {
    const oov = phonemizeEnglishOov(stripped, vocab);
    if (oov.length > 0) return oov;
  }
  // Generic fallback: try character/grapheme lookup in the dictionary, then Japanese fallback
  if (stripped.length > 1) {
    const pieces: string[] = [];
    let known = false;
    for (const ch of stripped) {
      const hit = entries.get(ch) ?? entries.get(ch.toLowerCase());
      for (const p of hit ?? []) {
        known = true;
        const m = findPhoneme(p, vocab, lang);
        if (m) pieces.push(m);
      }
    }
    if (known) return pieces.length > 0 ? pieces : ["SP"];
  }
  return phonemizeJapaneseSyllable(nfc, prevVowel, entries, vocab);
}

export function buildPhraseSequence(
  notes: RenderNote[],
  sampleRate: number,
  frameHz: number,
  vb: LoadedVoicebank,
  forcedLang = "auto",
): PhraseSequence {
  const vocab = vb.vocabs.dur.phonemeToId;
  const spToken = findPhoneme("SP", vocab) ?? "SP";

  const notePhonemes: NotePhonemes[] = [];
  let prevVowel = mapPhonemeToVocab("a", vocab) ?? spToken;

  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const lyric = n.lyric;
    const lang = resolveNoteLanguage(lyric, forcedLang, vb);
    let phs: string[];
    const rawText = lyric?.reading?.trim() || lyric?.surface?.trim() || "";
    const isSlur = (lyric && lyric.index > 0) || rawText === "+~" || rawText === "+*" || rawText === "+";
    if (isSlur) {
      phs = [prevVowel];
    } else {
      phs = phonemizeForLanguage(rawText || "a", lang, prevVowel, vb);
    }
    // OpenUtau DiffSingerBasePhonemizer.ProcessWord:
    // Nucleus vowel starts the note's timespan, except in Consonant-Glide-Vowel (e.g. k-y-a),
    // where the glide phoneme is the first phoneme inside the note's timespan.
    const kinds = phs.map((p) => symbolKind(dictionaryFor(vb, lang), p));
    let consonantCount = 0;
    const firstVowel = kinds.indexOf("vowel");
    if (firstVowel > 0) {
      if (firstVowel >= 2 && kinds[firstVowel - 1] === "glide" && kinds[firstVowel - 2] !== "vowel") {
        consonantCount = firstVowel - 1;
      } else {
        consonantCount = firstVowel;
      }
    }
    const lastVowelIdx = kinds.lastIndexOf("vowel");
    // A breath or rest continues too: SP and AP are vowels.
    if (lastVowelIdx >= 0) prevVowel = phs[lastVowelIdx];
    notePhonemes.push({ noteIndex: i, phonemes: phs, vowels: kinds.map((k) => k === "vowel"), consonantCount, lang });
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
    const endSec = n.end / sampleRate;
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
        prev.endSec = Math.max(prev.startSec, startSec);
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
    const durSec = w.endSec - w.startSec;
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

  // OpenUtau DurationsMsToFrames cumulative rounding so word_dur budgets match training data.
  const wordDurFrames = new BigInt64Array(wordDurSecList.length);
  let cumSec = 0;
  let prevCumFrames = 0;
  for (let i = 0; i < wordDurSecList.length; i++) {
    cumSec += wordDurSecList[i];
    const nextCumFrames = Math.max(prevCumFrames + 1, endFrame(cumSec * frameHz));
    wordDurFrames[i] = BigInt(nextCumFrames - prevCumFrames);
    prevCumFrames = nextCumFrames;
  }

  return {
    notePhonemes,
    tokens,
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
