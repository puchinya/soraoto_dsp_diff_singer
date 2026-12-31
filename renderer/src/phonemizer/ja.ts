/** Japanese kana / romaji phonemizer for OpenUtau DiffSinger voicebanks. */

/** Standard Japanese hiragana -> OpenUtau DiffSinger phoneme sequence. */
const KANA_TABLE: Record<string, string[]> = {
  // Vowels
  あ: ["a"], い: ["i"], う: ["u"], え: ["e"], お: ["o"],
  ぁ: ["a"], ぃ: ["i"], ぅ: ["u"], ぇ: ["e"], ぉ: ["o"],
  // K / G
  か: ["k", "a"], き: ["k", "i"], く: ["k", "u"], け: ["k", "e"], こ: ["k", "o"],
  きゃ: ["ky", "a"], きゅ: ["ky", "u"], きょ: ["ky", "o"], きぇ: ["ky", "e"],
  が: ["g", "a"], ぎ: ["g", "i"], ぐ: ["g", "u"], げ: ["g", "e"], ご: ["g", "o"],
  ぎゃ: ["gy", "a"], ぎゅ: ["gy", "u"], ぎょ: ["gy", "o"], ぎぇ: ["gy", "e"],
  // S / Z
  さ: ["s", "a"], し: ["sh", "i"], す: ["s", "u"], せ: ["s", "e"], そ: ["s", "o"],
  しゃ: ["sh", "a"], しゅ: ["sh", "u"], しょ: ["sh", "o"], しぇ: ["sh", "e"],
  すぃ: ["s", "i"],
  ざ: ["z", "a"], じ: ["j", "i"], ず: ["z", "u"], ぜ: ["z", "e"], ぞ: ["z", "o"],
  じゃ: ["j", "a"], じゅ: ["j", "u"], じょ: ["j", "o"], じぇ: ["j", "e"],
  ずぃ: ["z", "i"],
  // T / D
  た: ["t", "a"], ち: ["ch", "i"], つ: ["ts", "u"], て: ["t", "e"], と: ["t", "o"],
  ちゃ: ["ch", "a"], ちゅ: ["ch", "u"], ちょ: ["ch", "o"], ちぇ: ["ch", "e"],
  つぁ: ["ts", "a"], つぃ: ["ts", "i"], つぇ: ["ts", "e"], つぉ: ["ts", "o"],
  てぃ: ["t", "i"], とぅ: ["t", "u"],
  だ: ["d", "a"], ぢ: ["j", "i"], づ: ["z", "u"], で: ["d", "e"], ど: ["d", "o"],
  でぃ: ["d", "i"], どぅ: ["d", "u"], でゅ: ["dy", "u"],
  // N
  な: ["n", "a"], に: ["ny", "i"], ぬ: ["n", "u"], ね: ["n", "e"], の: ["n", "o"],
  にゃ: ["ny", "a"], にゅ: ["ny", "u"], にょ: ["ny", "o"], にぇ: ["ny", "e"],
  // H / B / P
  は: ["h", "a"], ひ: ["hy", "i"], ふ: ["f", "u"], へ: ["h", "e"], ほ: ["h", "o"],
  ひゃ: ["hy", "a"], ひゅ: ["hy", "u"], ひょ: ["hy", "o"], ひぇ: ["hy", "e"],
  ふぁ: ["f", "a"], ふぃ: ["f", "i"], ふぇ: ["f", "e"], ふぉ: ["f", "o"],
  ば: ["b", "a"], び: ["b", "i"], ぶ: ["b", "u"], べ: ["b", "e"], ぼ: ["b", "o"],
  びゃ: ["by", "a"], びゅ: ["by", "u"], びょ: ["by", "o"],
  ぱ: ["p", "a"], ぴ: ["p", "i"], ぷ: ["p", "u"], ぺ: ["p", "e"], ぽ: ["p", "o"],
  ぴゃ: ["py", "a"], ぴゅ: ["py", "u"], ぴょ: ["py", "o"],
  // M
  ま: ["m", "a"], み: ["m", "i"], む: ["m", "u"], め: ["m", "e"], も: ["m", "o"],
  みゃ: ["my", "a"], みゅ: ["my", "u"], みょ: ["my", "o"],
  // Y / R / W
  や: ["y", "a"], ゆ: ["y", "u"], よ: ["y", "o"], いぇ: ["y", "e"],
  ら: ["r", "a"], り: ["r", "i"], る: ["r", "u"], れ: ["r", "e"], ろ: ["r", "o"],
  りゃ: ["ry", "a"], りゅ: ["ry", "u"], りょ: ["ry", "o"],
  わ: ["w", "a"], を: ["o"], うぃ: ["w", "i"], うぇ: ["w", "e"], うぉ: ["w", "o"],
  // V
  ゔ: ["v", "u"], ゔぁ: ["v", "a"], ゔぃ: ["v", "i"], ゔぇ: ["v", "e"], ゔぉ: ["v", "o"],
  // Special
  ん: ["N"],
  っ: ["cl"],
};

const ROMAJI_TABLE: Record<string, string[]> = {
  a: ["a"], i: ["i"], u: ["u"], e: ["e"], o: ["o"], n: ["N"],
  ka: ["k", "a"], ki: ["k", "i"], ku: ["k", "u"], ke: ["k", "e"], ko: ["k", "o"],
  kya: ["ky", "a"], kyu: ["ky", "u"], kyo: ["ky", "o"],
  ga: ["g", "a"], gi: ["g", "i"], gu: ["g", "u"], ge: ["g", "e"], go: ["g", "o"],
  gya: ["gy", "a"], gyu: ["gy", "u"], gyo: ["gy", "o"],
  sa: ["s", "a"], shi: ["sh", "i"], si: ["sh", "i"], su: ["s", "u"], se: ["s", "e"], so: ["s", "o"],
  sha: ["sh", "a"], shu: ["sh", "u"], sho: ["sh", "o"],
  za: ["z", "a"], ji: ["j", "i"], zi: ["j", "i"], zu: ["z", "u"], ze: ["z", "e"], zo: ["z", "o"],
  ja: ["j", "a"], ju: ["j", "u"], jo: ["j", "o"],
  ta: ["t", "a"], chi: ["ch", "i"], ti: ["t", "i"], tsu: ["ts", "u"], tu: ["ts", "u"], te: ["t", "e"], to: ["t", "o"],
  cha: ["ch", "a"], chu: ["ch", "u"], cho: ["ch", "o"],
  da: ["d", "a"], di: ["d", "i"], du: ["d", "u"], de: ["d", "e"], do: ["d", "o"],
  na: ["n", "a"], ni: ["ny", "i"], nu: ["n", "u"], ne: ["n", "e"], no: ["n", "o"],
  nya: ["ny", "a"], nyu: ["ny", "u"], nyo: ["ny", "o"],
  ha: ["h", "a"], hi: ["hy", "i"], fu: ["f", "u"], hu: ["f", "u"], he: ["h", "e"], ho: ["h", "o"],
  hya: ["hy", "a"], hyu: ["hy", "u"], hyo: ["hy", "o"],
  fa: ["f", "a"], fi: ["f", "i"], fe: ["f", "e"], fo: ["f", "o"],
  ba: ["b", "a"], bi: ["b", "i"], bu: ["b", "u"], be: ["b", "e"], bo: ["b", "o"],
  bya: ["by", "a"], byu: ["by", "u"], byo: ["by", "o"],
  pa: ["p", "a"], pi: ["p", "i"], pu: ["p", "u"], pe: ["p", "e"], po: ["p", "o"],
  pya: ["py", "a"], pyu: ["py", "u"], pyo: ["py", "o"],
  ma: ["m", "a"], mi: ["m", "i"], mu: ["m", "u"], me: ["m", "e"], mo: ["m", "o"],
  mya: ["my", "a"], myu: ["my", "u"], myo: ["my", "o"],
  ya: ["y", "a"], yu: ["y", "u"], yo: ["y", "o"],
  ra: ["r", "a"], ri: ["r", "i"], ru: ["r", "u"], re: ["r", "e"], ro: ["r", "o"],
  rya: ["ry", "a"], ryu: ["ry", "u"], ryo: ["ry", "o"],
  wa: ["w", "a"], wo: ["o"],
};

/** Fallback aliases when a specific voicebank uses slightly different phoneme labels. */
const PHONEME_FALLBACKS: Record<string, string[]> = {
  ny: ["n"],
  hy: ["h"],
  ky: ["k"],
  gy: ["g"],
  by: ["b"],
  py: ["p"],
  my: ["m"],
  ry: ["r"],
  dy: ["d"],
  j: ["zy", "dj", "z"],
  ch: ["ty", "t"],
  sh: ["sy", "s"],
  ts: ["t"],
  f: ["h"],
  v: ["b"],
  AP: ["SP"],
  N: ["n", "u"],
};

export function katakanaToHiragana(text: string): string {
  let out = "";
  for (const ch of text.normalize("NFC")) {
    const code = ch.charCodeAt(0);
    // Katakana U+30A1..U+30F6 -> Hiragana U+3041..U+3096
    out += code >= 0x30a1 && code <= 0x30f6 ? String.fromCharCode(code - 0x60) : ch;
  }
  return out;
}

/** Strips trailing punctuation while keeping kana, ASCII letters, digits, and prolonged mark. */
function cleanLyric(raw: string): string {
  return katakanaToHiragana(raw)
    .replace(/[、。.,!?！？「」『』()（）\s]+/g, "")
    .trim();
}

/** The phoneme as the voicebank writes it: bare, or with the prefix of a multilingual one. */
export function findPhoneme(ph: string, vocab: ReadonlyMap<string, number>, lang = "ja"): string | null {
  return [ph, `${lang}/${ph}`, ...(lang === "ja" ? [`jp/${ph}`] : [])].find((name) => vocab.has(name)) ?? null;
}

/** Like findPhoneme, but falls back to a similar phoneme. Only for the built-in kana and romaji tables. */
export function mapPhonemeToVocab(ph: string, vocab: ReadonlyMap<string, number>): string | null {
  for (const name of [ph, ...(PHONEME_FALLBACKS[ph] ?? [])]) {
    const found = findPhoneme(name, vocab);
    if (found) return found;
  }
  return null;
}

export function phonemizeJapaneseSyllable(
  rawText: string,
  prevVowel: string,
  dictionary: ReadonlyMap<string, string[]>,
  vocab: ReadonlyMap<string, number>,
): string[] {
  const cleaned = cleanLyric(rawText);
  if (!cleaned || cleaned === "-" || cleaned === "ー" || cleaned === "_") {
    return [mapPhonemeToVocab(prevVowel, vocab) ?? mapPhonemeToVocab("a", vocab) ?? "SP"];
  }
  if (cleaned === "br" || cleaned === "breath" || cleaned === "AP") {
    const ap = mapPhonemeToVocab("AP", vocab) ?? mapPhonemeToVocab("SP", vocab);
    return ap ? [ap] : [];
  }

  // 1. Direct dictionary lookup (both original NFC and hiragana-normalized)
  const dictHit = dictionary.get(rawText.normalize("NFC")) ?? dictionary.get(cleaned) ?? dictionary.get(cleaned.toLowerCase());
  if (dictHit) {
    const mapped = dictHit.map((p) => findPhoneme(p, vocab)).filter((p): p is string => p !== null);
    return mapped.length > 0 ? mapped : ["SP"];
  }

  // 2. Direct kana table lookup
  const kanaHit = KANA_TABLE[cleaned];
  if (kanaHit) {
    const mapped = kanaHit.map((p) => mapPhonemeToVocab(p, vocab)).filter((p): p is string => p !== null);
    // A known kana whose phonemes the voicebank lacks, such as っ without "cl", is silent.
    return mapped.length > 0 ? mapped : ["SP"];
  }

  // 3. Direct romaji table lookup
  const romajiHit = ROMAJI_TABLE[cleaned.toLowerCase()];
  if (romajiHit) {
    const mapped = romajiHit.map((p) => mapPhonemeToVocab(p, vocab)).filter((p): p is string => p !== null);
    if (mapped.length > 0) return mapped;
  }

  // 4. Multi-character greedy decomposition (e.g., if a syllable has attached っ or trailing ん/ー)
  const out: string[] = [];
  let i = 0;
  let lastVowel = prevVowel;
  let known = false;
  while (i < cleaned.length) {
    if (cleaned[i] === "ー") {
      out.push(lastVowel);
      i++;
      continue;
    }
    const two = cleaned.slice(i, i + 2);
    const one = cleaned[i];
    const length = dictionary.has(two) || KANA_TABLE[two] ? two.length : 1;
    const piece = length === 1 ? one : two;
    const entry = dictionary.get(piece);
    for (const p of entry ?? KANA_TABLE[piece] ?? []) {
      known = true;
      // Similar phonemes stand in only for those of the built-in table.
      const m = entry ? findPhoneme(p, vocab) : mapPhonemeToVocab(p, vocab);
      if (!m) continue;
      out.push(m);
      if (/(?:^|\/)[aiueoN]$/.test(p)) lastVowel = m;
    }
    i += length;
  }

  if (out.length > 0) return out;
  if (known) return ["SP"];
  return [mapPhonemeToVocab("a", vocab) ?? "SP"];
}
