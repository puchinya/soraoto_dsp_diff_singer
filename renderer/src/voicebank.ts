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
  phonemesPath: string | null;
  variancePhonemesPath: string | null;
  languagesPath: string | null;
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

export interface ModuleEmbeddings {
  acoustic: Map<string, Float32Array>;
  dur: Map<string, Float32Array>;
  pitch: Map<string, Float32Array>;
  variance: Map<string, Float32Array>;
}

export interface LoadedVoicebank {
  archive: ZipArchive;
  config: VoicebankConfig;
  phonemeToId: Map<string, number>;
  idToPhoneme: string[];
  variancePhonemeToId: Map<string, number>;
  languages: Map<string, number>;
  /** Language-keyed dictionaries loaded so far (e.g. "ja", "en", "default"). */
  dictionariesByLang: Map<string, Map<string, string[]>>;
  /** Dictionary archive paths indexed by language tag for lazy on-demand loading. */
  dictPathsByLang: Map<string, string[]>;
  /** Loads and caches all dictionaries + symbol types for `lang` on demand. */
  ensureLanguageLoaded(lang: string): Promise<Map<string, string[]>>;
  /** Default/Japanese-preferred flat dictionary for convenience. */
  dictionary: Map<string, string[]>;
  vowels: Set<string>;
  glides: Set<string>;
  speakerEmbeddings: Map<string, Float32Array>;
  moduleEmbeddings: ModuleEmbeddings;
  externalVocoder: { bytes: Uint8Array; sampleRate: number; hopSize: number; numMelBins: number } | null;
}

function asObj(v: YamlValue | undefined): Record<string, YamlValue> {
  return v && typeof v === "object" && !Array.isArray(v) ? v : {};
}

function asStr(v: YamlValue | undefined): string | null {
  return typeof v === "string" && v.trim() ? v.trim() : null;
}

function asNum(v: YamlValue | undefined, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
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

export async function parsePhonemeTable(
  archive: ZipArchive,
  preferredPath: string | null,
): Promise<{
  phonemeToId: Map<string, number>;
  idToPhoneme: string[];
}> {
  const path =
    (preferredPath && archive.find(preferredPath)?.path) ??
    findFirst(archive, [
      "phonemes.json",
      "files/phonemes.json",
      "phonemes.txt",
      "dsdur/phonemes.txt",
      "dsdur/phonemes.json",
      "dsmain/phonemes.txt",
    ]);

  const phonemeToId = new Map<string, number>();
  const idToPhoneme: string[] = [];

  if (!path) {
    for (const ph of ["SP", "AP", "a", "i", "u", "e", "o"]) {
      phonemeToId.set(ph, idToPhoneme.length);
      idToPhoneme.push(ph);
    }
    return { phonemeToId, idToPhoneme };
  }

  const text = await archive.readText(path);
  if (path.toLowerCase().endsWith(".json")) {
    const parsed = JSON.parse(text) as Record<string, number> | string[];
    if (Array.isArray(parsed)) {
      parsed.forEach((ph, i) => {
        phonemeToId.set(ph, i);
        idToPhoneme[i] = ph;
      });
    } else {
      for (const [ph, id] of Object.entries(parsed)) {
        phonemeToId.set(ph, Number(id));
        if (idToPhoneme[Number(id)] === undefined) idToPhoneme[Number(id)] = ph;
      }
    }
  } else {
    for (const line of text.split(/\r?\n/)) {
      const ph = line.trim();
      if (!ph) continue;
      if (!phonemeToId.has(ph)) {
        phonemeToId.set(ph, idToPhoneme.length);
        idToPhoneme.push(ph);
      }
    }
  }
  return { phonemeToId, idToPhoneme };
}

async function parseSingleDictionary(
  archive: ZipArchive,
  path: string,
  target: Map<string, string[]>,
  vowels: Set<string>,
  glides: Set<string>,
): Promise<void> {
  if (!archive.has(path)) return;
  const text = await archive.readText(path);
  if (path.toLowerCase().endsWith(".yaml") || path.toLowerCase().endsWith(".yml")) {
    const parsed = asObj(parseYaml(text));
    const symbols = parsed.symbols;
    if (Array.isArray(symbols)) {
      for (const item of symbols) {
        const obj = asObj(item);
        const sym = asStr(obj.symbol);
        const type = asStr(obj.type);
        if (sym && (type === "vowel" || type === "liquid")) vowels.add(sym);
        else if (sym && (type === "glide" || type === "semivowel")) glides.add(sym);
      }
    }
    const entries = parsed.entries;
    if (Array.isArray(entries)) {
      for (const item of entries) {
        const obj = asObj(item);
        const grapheme = asStr(obj.grapheme);
        const ph = obj.phonemes;
        if (grapheme && Array.isArray(ph)) {
          target.set(grapheme, ph.map(String).filter(Boolean));
        } else if (grapheme && typeof ph === "string") {
          target.set(grapheme, ph.trim().split(/\s+/).filter(Boolean));
        }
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
}

function langTagFromDictPath(path: string): string {
  const base = path.split("/").at(-1)!.toLowerCase();
  const m = /(?:dsdict|dictionary)-([a-z]{2,3})(?:[-.]|$)/.exec(base);
  return m ? m[1] : "default";
}

async function readEmbedding(archive: ZipArchive, path: string): Promise<Float32Array | null> {
  const raw = await archive.readBytes(path);
  if (raw.byteLength < 4 || raw.byteLength % 4 !== 0) return null;
  const copy = new Uint8Array(raw.byteLength);
  copy.set(raw);
  return new Float32Array(copy.buffer);
}

function speakerKeyFromPath(raw: string): string {
  return raw.replaceAll("\\", "/").split("/").at(-1)!.replace(/\.emb$/i, "").trim();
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
  const charYamlPath = findFirst(archive, ["character.yaml"]);
  if (charYamlPath) {
    const charYaml = asObj(parseYaml(await archive.readText(charYamlPath)));
    name = asStr(charYaml.name) ?? name;
  } else {
    const charTxtPath = findFirst(archive, ["character.txt"]);
    if (charTxtPath) {
      const m = /^name=(.+)$/m.exec(await archive.readText(charTxtPath));
      if (m) name = m[1].trim();
    }
  }

  let sampleRate = asNum(rootCfg.sample_rate, 44100);
  let hopSize = asNum(rootCfg.hop_size, 512);
  let numMelBins = asNum(rootCfg.num_mel_bins, 128);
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
  const rawMaxDepth = asNum(rootCfg.max_depth, 1.0);
  const maxDepth = useContinuousAcceleration
    ? rawMaxDepth
    : rawMaxDepth > 1.0
      ? rawMaxDepth / 1000.0
      : rawMaxDepth;
  const parseMelBase = (v: YamlValue | undefined, fallback: "e" | "10"): "e" | "10" => {
    const s = asStr(v) ?? (typeof v === "number" ? String(v) : null);
    return s === "10" ? "10" : s === "e" ? "e" : fallback;
  };
  const acousticMelBase = parseMelBase(rootCfg.mel_base, "e");
  let vocoderMelBase: "e" | "10" = acousticMelBase;
  let vocoderPitchControllable = false;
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

  const linguisticPitchPath =
    resolveRelative(archive, "dspitch", asStr(pitchCfg.linguistic)) ??
    findFirst(archive, ["dspitch/linguistic.onnx", "files/linguistic-pitch.onnx"]) ??
    linguisticDurPath;

  const linguisticVariancePath =
    resolveRelative(archive, "dsvariance", asStr(varCfg.linguistic)) ??
    findFirst(archive, ["dsvariance/linguistic.onnx", "files/linguistic-variance.onnx"]) ??
    linguisticPitchPath;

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
  const rawVoc = asStr(rootCfg.vocoder);
  if (rawVoc) {
    const vocDir = rawVoc.toLowerCase().endsWith(".yaml")
      ? rawVoc.slice(0, rawVoc.lastIndexOf("/"))
      : rawVoc.toLowerCase().endsWith(".onnx")
        ? ""
        : rawVoc;
    if (rawVoc.toLowerCase().endsWith(".onnx")) {
      vocoderPath = resolveRelative(archive, rootDir, rawVoc);
    } else {
      const vocYamlPath = resolveRelative(archive, rootDir, vocDir ? `${vocDir}/vocoder.yaml` : rawVoc);
      if (vocYamlPath) {
        const vocCfg = asObj(parseYaml(await archive.readText(vocYamlPath)));
        sampleRate = asNum(vocCfg.sample_rate, sampleRate);
        hopSize = asNum(vocCfg.hop_size, hopSize);
        numMelBins = asNum(vocCfg.num_mel_bins, numMelBins);
        vocoderMelBase = parseMelBase(vocCfg.mel_base, vocoderMelBase);
        vocoderPitchControllable = asBool(vocCfg.pitch_controllable, vocoderPitchControllable);
        const yamlDir = vocYamlPath.includes("/") ? vocYamlPath.slice(0, vocYamlPath.lastIndexOf("/")) : "";
        vocoderPath = resolveRelative(archive, yamlDir, asStr(vocCfg.model));
      }
      if (!vocoderPath && vocDir) {
        const prefix = normalizePosix(rootDir ? `${rootDir}/${vocDir}` : vocDir) + "/";
        vocoderPath = archive.list().find((e) => e.path.startsWith(prefix) && e.path.toLowerCase().endsWith(".onnx"))?.path ?? null;
      }
    }
  }
  if (!vocoderPath) {
    const vocYamlPath = findFirst(archive, ["dsvocoder/vocoder.yaml", "vocoder.yaml"]);
    if (vocYamlPath) {
      const vocCfg = asObj(parseYaml(await archive.readText(vocYamlPath)));
      sampleRate = asNum(vocCfg.sample_rate, sampleRate);
      hopSize = asNum(vocCfg.hop_size, hopSize);
      numMelBins = asNum(vocCfg.num_mel_bins, numMelBins);
      vocoderMelBase = parseMelBase(vocCfg.mel_base, vocoderMelBase);
      vocoderPitchControllable = asBool(vocCfg.pitch_controllable, vocoderPitchControllable);
      const yamlDir = vocYamlPath.includes("/") ? vocYamlPath.slice(0, vocYamlPath.lastIndexOf("/")) : "";
      vocoderPath = resolveRelative(archive, yamlDir, asStr(vocCfg.model));
    }
    vocoderPath ??= findFirst(archive, ["dsvocoder/vocoder.onnx", "dsvocoder/model.onnx", "vocoder.onnx"]);
  }

  // External vocoder (raw .onnx or .zip/.oudep containing vocoder.onnx + vocoder.yaml)
  let externalVocoder: LoadedVoicebank["externalVocoder"] = null;
  if (vocoderBlob) {
    const head = new DataView(await vocoderBlob.slice(0, Math.min(4, vocoderBlob.size)).arrayBuffer());
    const isZip = vocoderBlob.size >= 4 && head.getUint32(0, true) === 0x04034b50;
    if (isZip) {
      const vocZip = await ZipArchive.open(vocoderBlob);
      const vocYamlPath = findFirst(vocZip, ["vocoder.yaml", "dsconfig.yaml"]);
      let extSr = sampleRate;
      let extHop = hopSize;
      let extMel = numMelBins;
      let extMelBase: "e" | "10" = acousticMelBase;
      let extPitchCtrl = false;
      let extModelPath: string | null = null;
      if (vocYamlPath) {
        const vocCfg = asObj(parseYaml(await vocZip.readText(vocYamlPath)));
        extSr = asNum(vocCfg.sample_rate, extSr);
        extHop = asNum(vocCfg.hop_size, extHop);
        extMel = asNum(vocCfg.num_mel_bins, extMel);
        extMelBase = parseMelBase(vocCfg.mel_base, extMelBase);
        extPitchCtrl = asBool(vocCfg.pitch_controllable, extPitchCtrl);
        const yamlDir = vocYamlPath.includes("/") ? vocYamlPath.slice(0, vocYamlPath.lastIndexOf("/")) : "";
        extModelPath = resolveRelative(vocZip, yamlDir, asStr(vocCfg.model));
      }
      extModelPath ??= vocZip.list().find((e) => e.path.toLowerCase().endsWith(".onnx"))?.path ?? null;
      if (!extModelPath) {
        throw new Error("External vocoder archive does not contain an .onnx model.");
      }
      externalVocoder = {
        bytes: await vocZip.readBytes(extModelPath),
        sampleRate: extSr,
        hopSize: extHop,
        numMelBins: extMel,
      };
      sampleRate = extSr;
      hopSize = extHop;
      numMelBins = extMel;
      vocoderMelBase = extMelBase;
      vocoderPitchControllable = extPitchCtrl;
    } else {
      externalVocoder = {
        bytes: new Uint8Array(await vocoderBlob.arrayBuffer()),
        sampleRate,
        hopSize,
        numMelBins,
      };
    }
  }

  if (!externalVocoder && !vocoderPath) {
    throw new Error("No vocoder found: this voicebank does not bundle a vocoder. Add one to the Vocoders slot.");
  }

  const phonemesPath = resolveRelative(archive, rootDir, asStr(rootCfg.phonemes));
  const variancePhonemesPath =
    resolveRelative(archive, "dsdur", asStr(durCfg.phonemes)) ??
    resolveRelative(archive, "dspitch", asStr(pitchCfg.phonemes)) ??
    resolveRelative(archive, "dsvariance", asStr(varCfg.phonemes)) ??
    phonemesPath;

  const { phonemeToId, idToPhoneme } = await parsePhonemeTable(archive, phonemesPath);
  const variancePhonemeToId =
    variancePhonemesPath && variancePhonemesPath !== phonemesPath
      ? (await parsePhonemeTable(archive, variancePhonemesPath)).phonemeToId
      : phonemeToId;

  // Languages map (languages.json)
  const languagesPath =
    resolveRelative(archive, rootDir, asStr(rootCfg.languages)) ??
    resolveRelative(archive, "dsdur", asStr(durCfg.languages)) ??
    findFirst(archive, ["languages.json", "files/languages.json"]);
  const languages = new Map<string, number>();
  if (languagesPath) {
    const parsed = JSON.parse(await archive.readText(languagesPath)) as Record<string, number>;
    for (const [k, v] of Object.entries(parsed)) languages.set(k.toLowerCase(), Number(v));
  }

  // Dictionaries grouped by language (preferring dsdict-*.yaml over plain dictionary-*.txt)
  const dictPaths = archive
    .list()
    .map((e) => e.path)
    .filter((p) => /(?:^|\/)(?:dsdict[^/]*\.ya?ml|dictionary[^/]*\.txt)$/i.test(p))
    .sort((a, b) => Number(a.endsWith(".txt")) - Number(b.endsWith(".txt")) || a.localeCompare(b));

  const dictionariesByLang = new Map<string, Map<string, string[]>>();
  const dictPathsByLang = new Map<string, string[]>();
  const vowels = new Set<string>(["a", "i", "u", "e", "o", "N", "A", "I", "U", "E", "O"]);
  const glides = new Set<string>(["y", "w", "j"]);

  for (const p of dictPaths) {
    const lang = langTagFromDictPath(p);
    let list = dictPathsByLang.get(lang);
    if (!list) {
      list = [];
      dictPathsByLang.set(lang, list);
    }
    list.push(p);
  }

  const ensureLanguageLoaded = async (rawLang: string): Promise<Map<string, string[]>> => {
    const lang = rawLang.toLowerCase();
    const cached = dictionariesByLang.get(lang);
    if (cached) return cached;
    const map = new Map<string, string[]>();
    dictionariesByLang.set(lang, map);
    const paths = dictPathsByLang.get(lang) ?? [];
    for (const p of paths) {
      await parseSingleDictionary(archive, p, map, vowels, glides);
    }
    return map;
  };

  // Eagerly parse default + ja dictionaries to keep initial load instant on 28-language voicebanks;
  // other languages (en, zh, ko, es, fr, de, ...) load lazily on first use via ensureLanguageLoaded().
  await ensureLanguageLoaded("default");
  await ensureLanguageLoaded("ja");
  const dictionary = new Map<string, string[]>();
  for (const [k, v] of dictionariesByLang.get("default") ?? []) dictionary.set(k, v);
  for (const [k, v] of dictionariesByLang.get("ja") ?? []) dictionary.set(k, v);

  // Speakers & per-module embeddings (.emb)
  const speakers: string[] = [];
  if (Array.isArray(rootCfg.speakers)) {
    for (const s of rootCfg.speakers) {
      if (typeof s === "string" && s.trim()) {
        const key = speakerKeyFromPath(s);
        if (key && !speakers.includes(key)) speakers.push(key);
      }
    }
  }

  const moduleEmbeddings: ModuleEmbeddings = {
    acoustic: new Map(),
    dur: new Map(),
    pitch: new Map(),
    variance: new Map(),
  };

  for (const entry of archive.list()) {
    if (!entry.path.toLowerCase().endsWith(".emb")) continue;
    const emb = await readEmbedding(archive, entry.path);
    if (!emb) continue;
    const key = speakerKeyFromPath(entry.path);
    if (!speakers.includes(key)) speakers.push(key);
    if (entry.path.startsWith("dsdur/")) moduleEmbeddings.dur.set(key, emb);
    else if (entry.path.startsWith("dspitch/")) moduleEmbeddings.pitch.set(key, emb);
    else if (entry.path.startsWith("dsvariance/")) moduleEmbeddings.variance.set(key, emb);
    else moduleEmbeddings.acoustic.set(key, emb);
  }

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
    acousticMelBase,
    vocoderMelBase,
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
    phonemesPath,
    variancePhonemesPath,
    languagesPath,
    dictPaths,
    speakers,
    useLangId: asBool(rootCfg.use_lang_id) || languages.size > 0,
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
    phonemeToId,
    idToPhoneme,
    variancePhonemeToId,
    languages,
    dictionariesByLang,
    dictPathsByLang,
    ensureLanguageLoaded,
    dictionary,
    vowels,
    glides,
    speakerEmbeddings: moduleEmbeddings.acoustic,
    moduleEmbeddings,
    externalVocoder,
  };
}
