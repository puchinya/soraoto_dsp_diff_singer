/** Note-list phonemizer turning §31.16 RenderNote[] into OpenUtau DiffSinger word & phoneme sequences.
 *  Supports Japanese + multilingual voicebank dictionaries (dsdict-<lang>.yaml / dictionary-<lang>.txt),
 *  script auto-detection, OpenUtau slurs (+~, +*), AP/SP/raw phoneme tokens, and C-G-V glide onset. */
import type { RenderLyric, RenderNote } from "../types.ts";
import type { LoadedVoicebank } from "../voicebank.ts";
import { mapPhonemeToVocab, phonemizeJapaneseSyllable } from "./ja.ts";

export interface NotePhonemes {
  noteIndex: number;
  phonemes: string[];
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
const NEUTRAL_TOKENS = new Set(["SP", "AP", "cl", "vf", "wh", "hh"]);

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

function mapPhonemeForLang(ph: string, lang: string, vocab: ReadonlyMap<string, number>): string | null {
  if (vocab.has(ph)) return ph;
  if (lang && vocab.has(`${lang}/${ph}`)) return `${lang}/${ph}`;
  const lower = ph.toLowerCase();
  if (vocab.has(lower)) return lower;
  if (lang && vocab.has(`${lang}/${lower}`)) return `${lang}/${lower}`;
  const upper = ph.toUpperCase();
  if (vocab.has(upper)) return upper;
  if (lang && vocab.has(`${lang}/${upper}`)) return `${lang}/${upper}`;
  if (lang === "ja") return mapPhonemeToVocab(ph, vocab);
  return null;
}

/** Resolves the target ISO 639-1 language tag for a note from forced language, lyric tag, and script. */
export function resolveNoteLanguage(
  lyric: RenderLyric | undefined,
  forcedLang: string,
  vb: LoadedVoicebank,
): string {
  const forced = forcedLang.trim().toLowerCase();
  if (forced && forced !== "auto") return forced;

  const text = (lyric?.reading?.trim() || lyric?.surface?.trim() || "").normalize("NFC");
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

  const tag = lyric?.language?.trim().toLowerCase().split(/[-_]/)[0] ?? "";
  if (tag && tag !== "auto" && (vb.dictPathsByLang.has(tag) || vb.languages.has(tag) || tag === "ja")) {
    // If host defaulted language to "ja" while the user typed an English word present in dsdict-en, prefer "en".
    if (tag === "ja" && /^[a-zA-Z'’-]+$/.test(text) && vb.dictPathsByLang.has("en")) {
      const enDict = vb.dictionariesByLang.get("en");
      if (enDict && enDict.has(text.toLowerCase()) && !vb.dictionary.has(text.toLowerCase())) {
        return "en";
      }
    }
    return tag;
  }

  if (hasCjk) return vb.dictPathsByLang.has("zh") ? "zh" : "ja";
  if (/^[a-zA-Z'’-]+$/.test(text) && vb.dictPathsByLang.has("en")) return "en";
  return "ja";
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
      const text = (n.lyric?.reading?.trim() || n.lyric?.surface?.trim() || "").normalize("NFC");
      const tag = n.lyric?.language?.trim().toLowerCase().split(/[-_]/)[0] ?? "";
      if (tag && tag !== "auto" && vb.dictPathsByLang.has(tag)) needed.add(tag);
      if (/^[a-zA-Z'’-]+$/.test(text) && vb.dictPathsByLang.has("en")) needed.add("en");
      if (/[\uac00-\ud7af\u1100-\u11ff]/.test(text) && vb.dictPathsByLang.has("ko")) needed.add("ko");
      if (/[\u4e00-\u9fff]/.test(text) && vb.dictPathsByLang.has("zh")) needed.add("zh");
      if (/[\u0400-\u04ff]/.test(text) && vb.dictPathsByLang.has("ru")) needed.add("ru");
      if (/[\u0600-\u06ff]/.test(text) && vb.dictPathsByLang.has("ar")) needed.add("ar");
      if (/[\u0e00-\u0e7f]/.test(text) && vb.dictPathsByLang.has("th")) needed.add("th");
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
    .map((p) => mapPhonemeForLang(p, "en", vocab) ?? mapPhonemeToVocab(p, vocab))
    .filter((p): p is string => p !== null);
}

function phonemizeForLanguage(
  rawText: string,
  lang: string,
  prevVowel: string,
  vb: LoadedVoicebank,
): string[] {
  const nfc = rawText.normalize("NFC").trim();
  const vocab = vb.phonemeToId;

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
  // Direct raw phoneme passthrough (e.g. "en/ae", "ja/a", "cl", "vf")
  if (vocab.has(nfc)) return [nfc];
  if (nfc.includes(" ")) {
    const parts = nfc.split(/\s+/).filter(Boolean);
    if (parts.length > 0 && parts.every((p) => vocab.has(p))) return parts;
  }

  // Language dictionary lookup (dsdict-<lang>.yaml / dictionary-<lang>.txt + default)
  const langDict = vb.dictionariesByLang.get(lang);
  const defDict = vb.dictionariesByLang.get("default");
  const stripped = nfc.replace(/[、。.,!?！？「」『』()（）"“”]+/g, "").trim();
  const lower = stripped.toLowerCase();
  const dictHit =
    langDict?.get(nfc) ??
    langDict?.get(stripped) ??
    langDict?.get(lower) ??
    defDict?.get(nfc) ??
    defDict?.get(lower);

  if (dictHit && dictHit.length > 0) {
    const mapped = dictHit
      .map((p) => mapPhonemeForLang(p, lang, vocab) ?? mapPhonemeToVocab(p, vocab))
      .filter((p): p is string => p !== null);
    if (mapped.length > 0) return mapped;
  }

  if (lang === "ja") {
    return phonemizeJapaneseSyllable(nfc, prevVowel, vb.dictionary, vocab);
  }
  if (lang === "en") {
    const oov = phonemizeEnglishOov(lower, vocab);
    if (oov.length > 0) return oov;
  }
  // Generic fallback: try character/grapheme lookup in langDict, then Japanese/default fallback
  if (langDict && stripped.length > 1) {
    const pieces: string[] = [];
    for (const ch of stripped) {
      const hit = langDict.get(ch) ?? langDict.get(ch.toLowerCase());
      if (hit) {
        for (const p of hit) {
          const m = mapPhonemeForLang(p, lang, vocab) ?? mapPhonemeToVocab(p, vocab);
          if (m) pieces.push(m);
        }
      }
    }
    if (pieces.length > 0) return pieces;
  }
  return phonemizeJapaneseSyllable(nfc, prevVowel, vb.dictionary, vocab);
}

function langIdForToken(token: string, defaultLangId: number, languages: ReadonlyMap<string, number>): number {
  if (NEUTRAL_TOKENS.has(token)) {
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
  forcedLang = "auto",
): PhraseSequence {
  const spToken = mapPhonemeToVocab("SP", vb.phonemeToId) ?? vb.idToPhoneme[0] ?? "SP";
  const spId = vb.phonemeToId.get(spToken) ?? 0;
  const spVarId = vb.variancePhonemeToId.get(spToken) ?? spId;
  const defaultJaLangId = vb.languages.get("ja") ?? 0;

  const notePhonemes: NotePhonemes[] = [];
  let prevVowel = mapPhonemeToVocab("a", vb.phonemeToId) ?? "a";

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
    const lastVowelIdx = isVowel.lastIndexOf(true);
    if (lastVowelIdx >= 0) prevVowel = phs[lastVowelIdx];
    notePhonemes.push({ noteIndex: i, phonemes: phs, consonantCount, lang });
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
    const nIdx = tokenNoteList[i];
    const noteLang = nIdx >= 0 ? notePhonemes[nIdx].lang : "ja";
    const noteLangId = vb.languages.get(noteLang) ?? defaultJaLangId;
    languageIds[i] = BigInt(langIdForToken(tokens[i], noteLangId, vb.languages));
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
