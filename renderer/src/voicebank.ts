/** OpenUtau DiffSinger v2 voicebank and vocoder loader. */
import { parseYaml, type YamlValue } from "./yaml.ts";
import { ZipArchive } from "./zip.ts";

export interface VoicebankConfig {
  name: string;
  sampleRate: number;
  hopSize: number;
  numMelBins: number;
  frameHz: number;
  durFrameHz: number;
  pitchFrameHz: number;
  varianceFrameHz: number;
  maxDepth: number;
  acousticMelBase: "e" | "10";
  vocoderMelBase: "e" | "10";
  vocoderPitchControllable: boolean;
  keyShiftRange: [number, number];
  acousticPath: string;
  linguisticDurPath: string | null;
  linguisticPitchPath: string | null;
  linguisticVariancePath: string | null;
  durationPath: string | null;
  pitchPath: string | null;
  variancePath: string | null;
  vocoderPath: string | null;
  dictPaths: string[];
  speakers: string[];
  useLangId: boolean;
  useKeyShiftEmbed: boolean;
  useSpeedEmbed: boolean;
  useEnergyEmbed: boolean;
  useBreathinessEmbed: boolean;
  useVoicingEmbed: boolean;
  useTensionEmbed: boolean;
  useContinuousAcceleration: boolean;
  useVariableDepth: boolean;
  predictEnergy: boolean;
  predictBreathiness: boolean;
  predictVoicing: boolean;
  predictTension: boolean;
  frameLengthMs: number;
}

/** Models of a voicebank that have their own dsconfig.yaml, phoneme table, and speaker list. */
export type ModuleName = "acoustic" | "dur" | "pitch" | "variance";

/** Phoneme and language IDs one model was trained with. */
export interface ModuleVocab {
  phonemeToId: Map<string, number>;
  languages: Map<string, number>;
  /** Archive path of the phoneme table, for error messages. */
  phonemesPath: string;
}

/** `speakers` of one dsconfig.yaml with the embedding of each, or null where the .emb file is missing or too short. */
export interface ModuleSpeakers {
  names: string[];
  embeddings: (Float32Array | null)[];
}

/** One subbank of character.yaml: the voice color and the speaker suffix it selects. */
export interface Subbank {
  color: string;
  suffix: string;
}

export type SymbolKind = "vowel" | "glide" | "other";

/** One dsdict-*.yaml or dictionary-*.txt. */
export interface PhonemeDictionary {
  entries: Map<string, string[]>;
  symbols: Map<string, SymbolKind>;
}

export interface LoadedVoicebank {
  archive: ZipArchive;
  config: VoicebankConfig;
  vocabs: Record<ModuleName, ModuleVocab>;
  speakers: Record<ModuleName, ModuleSpeakers | null>;
  subbanks: Subbank[];
  /** Dictionaries loaded so far by language tag, plus "default" for the untagged one. */
  dictionariesByLang: Map<string, PhonemeDictionary>;
  /** The dictionary that belongs to each language. Languages without their own use the untagged one. */
  dictPathByLang: Map<string, string>;
  /** Loads and caches the one dictionary that `lang` uses. */
  ensureLanguageLoaded(lang: string): Promise<PhonemeDictionary>;
  externalVocoder: { bytes: Uint8Array } | null;
}

function asObj(v: YamlValue | undefined): Record<string, YamlValue> {
  return v && typeof v === "object" && !Array.isArray(v) ? v : {};
}

function asStr(v: YamlValue | undefined): string | null {
  return typeof v === "string" && v.trim() ? v.trim() : null;
}

function asNum(v: YamlValue | undefined, fallback: number): number {
  const n = typeof v === "string" && v.trim() ? Number(v) : v; // a quoted number is a number too
  return typeof n === "number" && Number.isFinite(n) ? n : fallback;
}

function asBool(v: YamlValue | undefined, fallback = false): boolean {
  return typeof v === "boolean" ? v : fallback;
}

function normalizePosix(p: string): string {
  const parts = p.replaceAll("\\", "/").split("/");
  const stack: string[] = [];
  for (const seg of parts) {
    if (!seg || seg === ".") continue;
    if (seg === "..") stack.pop();
    else stack.push(seg);
  }
  return stack.join("/");
}

function resolveRelative(archive: ZipArchive, baseDir: string, candidate: string | null): string | null {
  if (!candidate) return null;
  const raw = candidate.replaceAll("\\", "/").trim();
  const combined = normalizePosix(baseDir ? `${baseDir}/${raw}` : raw);
  const hit1 = archive.find(combined);
  if (hit1) return hit1.path;
  const direct = normalizePosix(raw);
  const hit2 = archive.find(direct);
  if (hit2) return hit2.path;
  return null;
}

function findFirst(archive: ZipArchive, candidates: string[]): string | null {
  for (const c of candidates) {
    const found = archive.find(c);
    if (found) return found.path;
  }
  return null;
}

/** Phoneme IDs as OpenUtau DiffSingerUtils.LoadPhonemes reads them: the line number in a text table, also after empty lines. */
export function parsePhonemeTable(path: string, text: string): Map<string, number> {
  const phonemeToId = new Map<string, number>();
  if (path.toLowerCase().endsWith(".json")) {
    const parsed = JSON.parse(text) as Record<string, number> | string[];
    if (Array.isArray(parsed)) parsed.forEach((ph, i) => phonemeToId.set(ph, i));
    else for (const [ph, id] of Object.entries(parsed)) phonemeToId.set(ph, Number(id));
  } else {
    text.split(/\r\n|\n|\r/).forEach((line, i) => {
      const ph = line.trim();
      if (ph) phonemeToId.set(ph, i);
    });
  }
  return phonemeToId;
}

/** Token and language IDs for one model. Like OpenUtau, a phoneme without a language prefix has language 0,
 *  and a phoneme the model does not know is an error instead of silence. */
export function encodeTokens(
  tokens: string[],
  vb: LoadedVoicebank,
  module: ModuleName,
): { tokenIds: BigInt64Array; languageIds: BigInt64Array } {
  const { phonemeToId, languages, phonemesPath } = vb.vocabs[module];
  const tokenIds = new BigInt64Array(tokens.length);
  const languageIds = new BigInt64Array(tokens.length);
  tokens.forEach((token, i) => {
    const id = phonemeToId.get(token);
    if (id === undefined) {
      throw new Error(`Phoneme "${token}" is not supported by the ${module} model. Check ${phonemesPath} in the voicebank.`);
    }
    tokenIds[i] = BigInt(id);
    const slash = token.indexOf("/");
    languageIds[i] = BigInt(slash > 0 ? (languages.get(token.slice(0, slash).toLowerCase()) ?? 0) : 0);
  });
  return { tokenIds, languageIds };
}

const DEFAULT_VOWELS = new Set(["a", "i", "u", "e", "o", "N", "A", "I", "U", "E", "O"]);
const DEFAULT_GLIDES = new Set(["y", "w", "j"]);

/** Kind of a phoneme by the dictionary's `symbols`. Only phonemes that it does not declare use the built-in Japanese kinds. */
export function symbolKind(dictionary: PhonemeDictionary | undefined, phoneme: string): SymbolKind {
  const bare = phoneme.slice(phoneme.indexOf("/") + 1);
  // OpenUtau always adds SP and AP as vowels.
  if (bare === "SP" || bare === "AP") return "vowel";
  const declared = dictionary?.symbols.get(phoneme) ?? dictionary?.symbols.get(bare);
  if (declared) return declared;
  return DEFAULT_VOWELS.has(bare) ? "vowel" : DEFAULT_GLIDES.has(bare) ? "glide" : "other";
}

async function parseSingleDictionary(
  archive: ZipArchive,
  path: string,
): Promise<PhonemeDictionary> {
  const target = new Map<string, string[]>();
  const kinds = new Map<string, SymbolKind>();
  const text = await archive.readText(path);
  if (path.toLowerCase().endsWith(".yaml") || path.toLowerCase().endsWith(".yml")) {
    const parsed = asObj(parseYaml(text, true)); // names such as 9 stay text
    const symbols = parsed.symbols;
    if (Array.isArray(symbols)) {
      for (const item of symbols) {
        const obj = asObj(item);
        const sym = asStr(obj.symbol);
        const type = asStr(obj.type);
        // OpenUtau G2pDictionary.AddSymbol: semivowels and liquids are glides.
        if (sym) kinds.set(sym, type === "vowel" ? "vowel" : type === "semivowel" || type === "liquid" ? "glide" : "other");
      }
    }
    const entries = parsed.entries;
    if (Array.isArray(entries)) {
      for (const item of entries) {
        const obj = asObj(item);
        const grapheme = asStr(obj.grapheme);
        const ph = obj.phonemes;
        const listed = Array.isArray(ph) ? ph.map(String) : typeof ph === "string" ? ph.trim().split(/\s+/) : null;
        // OpenUtau G2pDictionary leaves out phonemes that `symbols` does not declare.
        if (grapheme && listed) target.set(grapheme, listed.filter((p) => p && (kinds.size === 0 || kinds.has(p))));
      }
    }
  } else {
    for (const raw of text.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const tab = line.indexOf("\t");
      if (tab > 0) {
        const grapheme = line.slice(0, tab).trim();
        const phs = line.slice(tab + 1).trim().split(/\s+/).filter(Boolean);
        if (grapheme && phs.length && !target.has(grapheme)) target.set(grapheme, phs);
      }
    }
  }
  return { entries: target, symbols: kinds };
}

const DICTIONARY_FILE = /(?:^|\/)(?:dsdict(?:-([^/]+))?\.ya?ml|dictionary(?:-([^/]+))?\.txt)$/i;

/** Dictionaries that OpenUtau names by more than the language. */
const DICTIONARY_LANGUAGES: Record<string, string> = { "zh-yue": "yue", "fr-millefeuille": "fr", "de-marzipan": "de" };

/** What the name of a dictionary says after "-", as a language tag, or "default" for dsdict.yaml and dictionary.txt.
 *  Other names, such as dsdict-en-tgm.yaml, stay whole and match no language. */
function langTagFromDictPath(path: string): string {
  const m = DICTIONARY_FILE.exec(path.toLowerCase());
  const tag = m?.[1] ?? m?.[2] ?? "default";
  return DICTIONARY_LANGUAGES[tag] ?? tag;
}

/** The one dictionary for `lang`, as OpenUtau DiffSingerBasePhonemizer.LoadG2p chooses it: dsdict-<lang>.yaml, or else
 *  dsdict.yaml, both in dsdur/. Voicebanks without them there may have them elsewhere or as dictionary*.txt. */
function chooseDictionary(paths: string[], lang: string): string | null {
  const yaml = paths.filter((p) => !p.toLowerCase().endsWith(".txt"));
  const inDur = (p: string) => p.toLowerCase().startsWith("dsdur/");
  const ofOther = (p: string) => /^ds(?:pitch|variance)\//i.test(p);
  const pools = [
    yaml.filter(inDur),
    yaml.filter((p) => !inDur(p) && !ofOther(p)),
    paths.filter((p) => p.toLowerCase().endsWith(".txt")),
    yaml.filter(ofOther),
  ];
  for (const pool of pools) {
    for (const tag of [lang, "default"]) {
      // The shortest name is the plain one, as dsdict-fr.yaml before dsdict-fr-millefeuille.yaml.
      const [hit] = pool.filter((p) => langTagFromDictPath(p) === tag).sort((a, b) => a.length - b.length || a.localeCompare(b));
      if (hit) return hit;
    }
  }
  return null;
}

async function loadSpeakers(archive: ZipArchive, cfgPath: string, cfg: Record<string, YamlValue>): Promise<ModuleSpeakers | null> {
  // Names such as 01 or 1.10 stay text.
  const { speakers } = asObj(parseYaml(await archive.readText(cfgPath), true));
  if (!Array.isArray(speakers)) return null;
  const dir = cfgPath.includes("/") ? cfgPath.slice(0, cfgPath.lastIndexOf("/")) : "";
  const names = speakers.filter((s) => typeof s === "string").map((s) => s.trim().replace(/\.emb$/i, ""));
  const size = asNum(cfg.hidden_size, 256);
  const embeddings = await Promise.all(
    names.map(async (name) => {
      const path = normalizePosix(`${dir}/${name}.emb`);
      if (!archive.has(path)) return null;
      const raw = await archive.readBytes(path);
      return raw.byteLength < size * 4 ? null : new Float32Array(raw.slice(0, size * 4).buffer);
    }),
  );
  return { names, embeddings };
}

function parseSubbanks(value: YamlValue | undefined): Subbank[] {
  if (!Array.isArray(value)) return [];
  const text = (v: YamlValue | undefined) => (typeof v === "string" ? v : "");
  return value.map((item) => {
    const { color, suffix } = asObj(item);
    return { color: text(color), suffix: text(suffix) };
  });
}

/** Speaker suffix while no speaker is chosen. OpenUtau has two rules. The duration model uses the first subbank
 *  (DiffSingerBasePhonemizer.GetSpeakerAtIndex without a voice color). The other models use the first subbank of the first
 *  color in sorted order, where no color comes first (PhraseSource, with the voice color expression at 0). */
export function defaultSpeaker(subbanks: Subbank[], module: ModuleName): string {
  if (module === "dur") return subbanks[0]?.suffix ?? "";
  const [color] = subbanks.map((b) => b.color).sort((a, b) => a.localeCompare(b, "en"));
  return subbanks.find((b) => b.color === color)?.suffix ?? "";
}

/** Index of a speaker by its whole name or the last parts of its path, or -1
 *  (OpenUtau DiffSingerSpeakerEmbedManager.getSpeakerIndexBySuffix). */
export function speakerIndex(names: string[], suffix: string): number {
  const exact = names.indexOf(suffix);
  if (exact >= 0) return exact;
  const end = suffix.split(/[\\/]/);
  return names.findIndex((n) => {
    const parts = n.split(/[\\/]/).slice(-end.length);
    return parts.length === end.length && parts.every((p, i) => p === end[i]);
  });
}

/** How a model makes or reads a mel spectrogram. Defaults: OpenUtau DsConfig and DsVocoderConfig. */
function melSettings(cfg: Record<string, YamlValue>, file: string) {
  const mel = {
    sample_rate: asNum(cfg.sample_rate, 44100),
    hop_size: asNum(cfg.hop_size, 512),
    win_size: asNum(cfg.win_size, 2048),
    fft_size: asNum(cfg.fft_size, 2048),
    num_mel_bins: asNum(cfg.num_mel_bins, 128),
    mel_fmin: asNum(cfg.mel_fmin, 40),
    mel_fmax: asNum(cfg.mel_fmax, 16000),
    mel_scale: String(cfg.mel_scale ?? "slaney"),
    mel_base: String(cfg.mel_base ?? "10") as "10" | "e",
  };
  const check = (ok: boolean, key: keyof typeof mel, rule: string) => {
    if (!ok) throw new Error(`${key} in ${file} must be ${rule}, but it is ${mel[key]}.`);
  };
  check(mel.num_mel_bins >= 1 && mel.num_mel_bins <= 255, "num_mel_bins", "between 1 and 255");
  check(mel.mel_base === "10" || mel.mel_base === "e", "mel_base", '"10" or "e"');
  check(mel.mel_scale === "slaney" || mel.mel_scale === "htk", "mel_scale", '"slaney" or "htk"');
  return mel;
}

/** A vocoder that reads the mel spectrogram in another way gives wrong pitch or noise. Only mel_base can be converted. */
function checkVocoderMatches(acoustic: ReturnType<typeof melSettings>, vocoder: ReturnType<typeof melSettings>): void {
  const wrong = (Object.keys(acoustic) as (keyof typeof acoustic)[]).filter((key) => {
    const [a, v] = [acoustic[key], vocoder[key]];
    return key !== "mel_base" && (typeof a === "number" && typeof v === "number" ? Math.abs(a - v) > 1e-5 : a !== v);
  });
  if (wrong.length === 0) return;
  const list = wrong.map((key) => `${key} (vocoder ${vocoder[key]}, voicebank ${acoustic[key]})`).join(", ");
  throw new Error(`The vocoder does not fit this voicebank: ${list}. Choose a vocoder made with the same settings as dsconfig.yaml.`);
}

export async function loadVoicebank(voicebankBlob: Blob, vocoderBlob?: Blob | null): Promise<LoadedVoicebank> {
  const archive = await ZipArchive.open(voicebankBlob);
  const rootConfigPath = findFirst(archive, ["dsconfig.yaml", "dsmain/dsconfig.yaml"]);
  if (!rootConfigPath) {
    throw new Error("Invalid DiffSinger voicebank: dsconfig.yaml was not found.");
  }
  const rootDir = rootConfigPath.includes("/") ? rootConfigPath.slice(0, rootConfigPath.lastIndexOf("/")) : "";
  const rootCfg = asObj(parseYaml(await archive.readText(rootConfigPath)));

  // Sub-configs (OpenUtau v2 modular layout)
  const durCfgPath = findFirst(archive, ["dsdur/dsconfig.yaml"]);
  const pitchCfgPath = findFirst(archive, ["dspitch/dsconfig.yaml"]);
  const varCfgPath = findFirst(archive, ["dsvariance/dsconfig.yaml"]);
  const durCfg = durCfgPath ? asObj(parseYaml(await archive.readText(durCfgPath))) : {};
  const pitchCfg = pitchCfgPath ? asObj(parseYaml(await archive.readText(pitchCfgPath))) : {};
  const varCfg = varCfgPath ? asObj(parseYaml(await archive.readText(varCfgPath))) : {};

  // Character name
  let name = "DiffSinger";
  let subbanks: Subbank[] = [];
  const charYamlPath = findFirst(archive, ["character.yaml"]);
  if (charYamlPath) {
    const charYaml = asObj(parseYaml(await archive.readText(charYamlPath), true));
    name = asStr(charYaml.name) ?? name;
    subbanks = parseSubbanks(charYaml.subbanks);
  } else {
    const charTxtPath = findFirst(archive, ["character.txt"]);
    if (charTxtPath) {
      const m = /^name=(.+)$/m.exec(await archive.readText(charTxtPath));
      if (m) name = m[1].trim();
    }
  }

  const sampleRate = asNum(rootCfg.sample_rate, 44100);
  const hopSize = asNum(rootCfg.hop_size, 512);
  const numMelBins = asNum(rootCfg.num_mel_bins, 128);
  const acousticFrameHz = sampleRate / hopSize;
  const moduleFrameHz = (cfg: Record<string, YamlValue>) => {
    const sr = asNum(cfg.sample_rate, sampleRate);
    const hop = asNum(cfg.hop_size, hopSize);
    return sr > 0 && hop > 0 ? sr / hop : acousticFrameHz;
  };
  const durFrameHz = moduleFrameHz(durCfg);
  const pitchFrameHz = moduleFrameHz(pitchCfg);
  const varianceFrameHz = moduleFrameHz(varCfg);
  const useContinuousAcceleration = asBool(rootCfg.use_continuous_acceleration);
  const useVariableDepth = asBool(rootCfg.use_variable_depth, asBool(rootCfg.use_shallow_diffusion));
  // Steps out of 1000 for the older models.
  const maxDepth = asNum(rootCfg.max_depth, 0) / (useContinuousAcceleration ? 1 : 1000);
  if (useVariableDepth && maxDepth < 0) {
    throw new Error("Invalid DiffSinger voicebank: max_depth in dsconfig.yaml must not be negative.");
  }
  const acousticMel = melSettings(rootCfg, "dsconfig.yaml");
  const augArgs = asObj(rootCfg.augmentation_args);
  const rps = asObj(augArgs.random_pitch_shifting);
  const rawRange = Array.isArray(rps.range) ? rps.range : null;
  const keyShiftRange: [number, number] =
    rawRange && rawRange.length >= 2 && typeof rawRange[0] === "number" && typeof rawRange[1] === "number"
      ? [rawRange[0], rawRange[1]]
      : [-5, 5];

  const acousticPath =
    resolveRelative(archive, rootDir, asStr(rootCfg.acoustic)) ??
    findFirst(archive, ["acoustic.onnx", "files/acoustic.onnx", "dsmain/acoustic.onnx"]);
  if (!acousticPath) {
    throw new Error("Invalid DiffSinger voicebank: acoustic.onnx was not found.");
  }

  const linguisticDurPath =
    resolveRelative(archive, "dsdur", asStr(durCfg.linguistic)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.linguistic)) ??
    findFirst(archive, ["dsdur/linguistic.onnx", "files/linguistic-dur.onnx", "linguistic.onnx"]);

  const ownLinguisticPitchPath =
    resolveRelative(archive, "dspitch", asStr(pitchCfg.linguistic)) ??
    findFirst(archive, ["dspitch/linguistic.onnx", "files/linguistic-pitch.onnx"]);
  const linguisticPitchPath = ownLinguisticPitchPath ?? linguisticDurPath;

  const ownLinguisticVariancePath =
    resolveRelative(archive, "dsvariance", asStr(varCfg.linguistic)) ??
    findFirst(archive, ["dsvariance/linguistic.onnx", "files/linguistic-variance.onnx"]);
  const linguisticVariancePath = ownLinguisticVariancePath ?? linguisticPitchPath;

  const durationPath =
    resolveRelative(archive, "dsdur", asStr(durCfg.dur)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.dur)) ??
    findFirst(archive, ["dsdur/dur.onnx", "files/dur.onnx", "dur.onnx"]);

  const pitchPath =
    resolveRelative(archive, "dspitch", asStr(pitchCfg.pitch)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.pitch)) ??
    findFirst(archive, ["dspitch/pitch.onnx", "files/pitch.onnx", "pitch.onnx"]);

  const variancePath =
    resolveRelative(archive, "dsvariance", asStr(varCfg.variance)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.variance)) ??
    findFirst(archive, ["dsvariance/variance.onnx", "files/variance.onnx", "variance.onnx"]);

  // Bundled vocoder detection
  let vocoderPath: string | null = null;
  let vocoderCfg: Record<string, YamlValue> | null = null;
  let vocoderCfgPath = "vocoder.yaml";
  const firstOnnxIn = (dir: string) =>
    archive.list().find((e) => e.path.startsWith(`${dir}/`) && e.path.toLowerCase().endsWith(".onnx"))?.path ?? null;
  const useVocoderYaml = async (path: string) => {
    const vocCfg = asObj(parseYaml(await archive.readText(path)));
    const yamlDir = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
    vocoderPath =
      resolveRelative(archive, yamlDir, asStr(vocCfg.model)) ??
      findFirst(archive, ["model.onnx", "vocoder.onnx"].map((f) => normalizePosix(`${yamlDir}/${f}`)).filter((p) => p !== acousticPath)) ??
      // Any model will do in a folder of its own, but not beside the other models of the voicebank.
      (yamlDir && yamlDir !== rootDir ? firstOnnxIn(yamlDir) : null);
    if (!vocoderPath) return; // the settings belong to the missing model
    vocoderCfg = vocCfg;
    vocoderCfgPath = path;
  };
  // OpenUtau DiffSingerSinger.getVocoder: dsvocoder/ of the voicebank comes before the one that dsconfig.yaml names.
  const bundledYaml = findFirst(archive, [normalizePosix(`${rootDir}/dsvocoder/vocoder.yaml`), "dsvocoder/vocoder.yaml"]);
  if (bundledYaml) await useVocoderYaml(bundledYaml);
  const rawVoc = asStr(rootCfg.vocoder);
  if (!vocoderPath && rawVoc) {
    const isYaml = rawVoc.toLowerCase().endsWith(".yaml");
    if (rawVoc.toLowerCase().endsWith(".onnx")) {
      vocoderPath = resolveRelative(archive, rootDir, rawVoc);
    } else {
      const vocYamlPath = resolveRelative(archive, rootDir, isYaml ? rawVoc : `${rawVoc}/vocoder.yaml`);
      if (vocYamlPath) await useVocoderYaml(vocYamlPath);
      else if (!isYaml) vocoderPath = firstOnnxIn(normalizePosix(`${rootDir}/${rawVoc}`));
    }
  }
  if (!vocoderPath) {
    const vocYamlPath = findFirst(archive, ["vocoder.yaml"]);
    if (vocYamlPath) await useVocoderYaml(vocYamlPath);
    vocoderPath ??= findFirst(archive, ["dsvocoder/vocoder.onnx", "dsvocoder/model.onnx", "vocoder.onnx"]);
  }

  // External vocoder (raw .onnx or .zip/.oudep containing vocoder.onnx + vocoder.yaml)
  let externalVocoder: LoadedVoicebank["externalVocoder"] = null;
  if (vocoderBlob) {
    const head = new DataView(await vocoderBlob.slice(0, Math.min(4, vocoderBlob.size)).arrayBuffer());
    const isZip = vocoderBlob.size >= 4 && head.getUint32(0, true) === 0x04034b50;
    vocoderCfg = null;
    if (isZip) {
      const vocZip = await ZipArchive.open(vocoderBlob);
      const vocYamlPath = findFirst(vocZip, ["vocoder.yaml", "dsconfig.yaml"]);
      let extModelPath: string | null = null;
      if (vocYamlPath) {
        const vocCfg = asObj(parseYaml(await vocZip.readText(vocYamlPath)));
        vocoderCfg = vocCfg;
        vocoderCfgPath = vocYamlPath;
        const yamlDir = vocYamlPath.includes("/") ? vocYamlPath.slice(0, vocYamlPath.lastIndexOf("/")) : "";
        extModelPath = resolveRelative(vocZip, yamlDir, asStr(vocCfg.model) ?? "model.onnx");
      }
      extModelPath ??= vocZip.list().find((e) => e.path.toLowerCase().endsWith(".onnx"))?.path ?? null;
      if (!extModelPath) {
        throw new Error("External vocoder archive does not contain an .onnx model.");
      }
      externalVocoder = { bytes: await vocZip.readBytes(extModelPath) };
    } else {
      externalVocoder = { bytes: new Uint8Array(await vocoderBlob.arrayBuffer()) };
    }
  }

  if (!externalVocoder && !vocoderPath) {
    throw new Error("No vocoder found: this voicebank does not bundle a vocoder. Add one to the Vocoders slot.");
  }

  // A vocoder without vocoder.yaml says nothing about itself, so it counts as made for this voicebank.
  const vocoderMel = vocoderCfg ? melSettings(vocoderCfg, vocoderCfgPath) : acousticMel;
  checkVocoderMatches(acousticMel, vocoderMel);
  const vocoderPitchControllable = asBool(asObj(vocoderCfg).pitch_controllable);

  // Phoneme and language IDs. Each model has its own table next to its dsconfig.yaml. Voicebanks in one folder share the acoustic one.
  const readVocab = async (dir: string, cfg: Record<string, YamlValue>, shared: ModuleVocab | null): Promise<ModuleVocab> => {
    const own = (file: string) => archive.find(normalizePosix(`${dir}/${file}`))?.path ?? null;
    const phonemesPath =
      resolveRelative(archive, dir, asStr(cfg.phonemes)) ??
      own("phonemes.txt") ??
      (shared
        ? null
        : findFirst(archive, ["phonemes.json", "files/phonemes.json", "phonemes.txt", "dsdur/phonemes.txt", "dsdur/phonemes.json", "dsmain/phonemes.txt"]));
    if (!phonemesPath && !shared) {
      throw new Error("Invalid DiffSinger voicebank: the phoneme table (phonemes.txt or phonemes.json) was not found.");
    }
    const namedLanguages = asStr(cfg.languages);
    const languagesPath =
      resolveRelative(archive, dir, namedLanguages) ?? (shared ? null : findFirst(archive, ["languages.json", "files/languages.json", "dsdur/languages.json"]));
    const languages = languagesPath
      ? new Map(Object.entries(JSON.parse(await archive.readText(languagesPath)) as Record<string, number>).map(([k, v]) => [k.toLowerCase(), Number(v)]))
      : (shared?.languages ?? new Map<string, number>());
    return phonemesPath
      ? { phonemeToId: parsePhonemeTable(phonemesPath, await archive.readText(phonemesPath)), languages, phonemesPath }
      : { ...shared!, languages };
  };
  const acousticVocab = await readVocab(rootDir, rootCfg, null);
  const durVocab = durCfgPath ? await readVocab("dsdur", durCfg, acousticVocab) : acousticVocab;
  // A model without a linguistic encoder runs the one of the model before it, which needs the IDs of that model.
  const pitchVocab =
    !ownLinguisticPitchPath ? durVocab : pitchCfgPath ? await readVocab("dspitch", pitchCfg, acousticVocab) : acousticVocab;
  const varianceVocab =
    !ownLinguisticVariancePath ? pitchVocab : varCfgPath ? await readVocab("dsvariance", varCfg, acousticVocab) : acousticVocab;

  const dictPaths = archive
    .list()
    .map((e) => e.path)
    .filter((p) => DICTIONARY_FILE.test(p));
  const dictPathByLang = new Map<string, string>();
  for (const lang of new Set(dictPaths.map(langTagFromDictPath))) {
    const path = chooseDictionary(dictPaths, lang);
    if (path && langTagFromDictPath(path) === lang) dictPathByLang.set(lang, path);
  }
  const dictionariesByLang = new Map<string, PhonemeDictionary>();
  const ensureLanguageLoaded = async (rawLang: string): Promise<PhonemeDictionary> => {
    const lang = rawLang.toLowerCase();
    const cached = dictionariesByLang.get(lang);
    if (cached) return cached;
    const path = dictPathByLang.get(lang);
    const loaded = path
      ? await parseSingleDictionary(archive, path)
      : lang === "default"
        ? { entries: new Map(), symbols: new Map() }
        : await ensureLanguageLoaded("default");
    dictionariesByLang.set(lang, loaded);
    return loaded;
  };
  // The others load on first use, as a voicebank may have many languages.
  await ensureLanguageLoaded("default");
  await ensureLanguageLoaded("ja");

  // Speakers of each model. A model without its own dsconfig.yaml uses the main one.
  const acousticSpeakers = await loadSpeakers(archive, rootConfigPath, rootCfg);
  const speakersOf = async (cfgPath: string | null, cfg: Record<string, YamlValue>) =>
    cfgPath ? loadSpeakers(archive, cfgPath, cfg) : acousticSpeakers;
  const moduleSpeakers = {
    acoustic: acousticSpeakers,
    dur: await speakersOf(durCfgPath, durCfg),
    pitch: await speakersOf(pitchCfgPath, pitchCfg),
    variance: await speakersOf(varCfgPath, varCfg),
  };

  const config: VoicebankConfig = {
    name,
    sampleRate,
    hopSize,
    numMelBins,
    frameHz: sampleRate / hopSize,
    durFrameHz,
    pitchFrameHz,
    varianceFrameHz,
    maxDepth,
    acousticMelBase: acousticMel.mel_base,
    vocoderMelBase: vocoderMel.mel_base,
    vocoderPitchControllable,
    keyShiftRange,
    acousticPath,
    linguisticDurPath,
    linguisticPitchPath,
    linguisticVariancePath,
    durationPath,
    pitchPath,
    variancePath,
    vocoderPath,
    dictPaths,
    speakers: acousticSpeakers?.names ?? [],
    useLangId: asBool(rootCfg.use_lang_id) || acousticVocab.languages.size > 0,
    useKeyShiftEmbed: asBool(rootCfg.use_key_shift_embed),
    useSpeedEmbed: asBool(rootCfg.use_speed_embed),
    useEnergyEmbed: asBool(rootCfg.use_energy_embed),
    useBreathinessEmbed: asBool(rootCfg.use_breathiness_embed),
    useVoicingEmbed: asBool(rootCfg.use_voicing_embed),
    useTensionEmbed: asBool(rootCfg.use_tension_embed),
    useContinuousAcceleration,
    useVariableDepth,
    predictEnergy: asBool(varCfg.predict_energy, asBool(rootCfg.use_energy_embed)),
    predictBreathiness: asBool(varCfg.predict_breathiness, asBool(rootCfg.use_breathiness_embed)),
    predictVoicing: asBool(varCfg.predict_voicing, asBool(rootCfg.use_voicing_embed)),
    predictTension: asBool(varCfg.predict_tension, asBool(rootCfg.use_tension_embed)),
    frameLengthMs: (hopSize / sampleRate) * 1000,
  };

  return {
    archive,
    config,
    vocabs: { acoustic: acousticVocab, dur: durVocab, pitch: pitchVocab, variance: varianceVocab },
    speakers: moduleSpeakers,
    subbanks,
    dictionariesByLang,
    dictPathByLang,
    ensureLanguageLoaded,
    externalVocoder,
  };
}
