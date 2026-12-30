/** OpenUtau DiffSinger v2 voicebank and vocoder loader. */
import { parseYaml, type YamlValue } from "./yaml.ts";
import { ZipArchive } from "./zip.ts";

export interface VoicebankConfig {
  name: string;
  sampleRate: number;
  hopSize: number;
  numMelBins: number;
  frameHz: number;
  acousticPath: string;
  linguisticPath: string | null;
  durationPath: string | null;
  pitchPath: string | null;
  variancePath: string | null;
  vocoderPath: string | null;
  phonemesPath: string | null;
  dictPaths: string[];
  speakers: string[];
  useKeyShiftEmbed: boolean;
  useSpeedEmbed: boolean;
  useEnergyEmbed: boolean;
  useBreathinessEmbed: boolean;
  useVoicingEmbed: boolean;
  useTensionEmbed: boolean;
  useContinuousAcceleration: boolean;
  predictEnergy: boolean;
  predictBreathiness: boolean;
  predictVoicing: boolean;
  predictTension: boolean;
  frameLengthMs: number;
}

export interface LoadedVoicebank {
  archive: ZipArchive;
  config: VoicebankConfig;
  phonemeToId: Map<string, number>;
  idToPhoneme: string[];
  dictionary: Map<string, string[]>;
  vowels: Set<string>;
  speakerEmbeddings: Map<string, Float32Array>;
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

function resolveRelative(archive: ZipArchive, baseDir: string, candidate: string | null): string | null {
  if (!candidate) return null;
  const clean = candidate.replaceAll("\\", "/").replace(/^\.\/+/, "").replace(/^\/+/, "");
  const combined = baseDir ? `${baseDir}/${clean}` : clean;
  if (archive.has(combined)) return archive.find(combined)!.path;
  if (archive.has(clean)) return archive.find(clean)!.path;
  return null;
}

function findFirst(archive: ZipArchive, candidates: string[]): string | null {
  for (const c of candidates) {
    const found = archive.find(c);
    if (found) return found.path;
  }
  return null;
}

export async function parsePhonemeTable(archive: ZipArchive, preferredPath: string | null): Promise<{
  phonemeToId: Map<string, number>;
  idToPhoneme: string[];
}> {
  const path =
    (preferredPath && archive.find(preferredPath)?.path) ??
    findFirst(archive, ["phonemes.json", "phonemes.txt", "dsdur/phonemes.txt", "dsdur/phonemes.json", "dsmain/phonemes.txt"]);

  const phonemeToId = new Map<string, number>();
  const idToPhoneme: string[] = [];

  if (!path) {
    // Minimal safe fallback vocabulary if a test archive omits phonemes.txt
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
        idToPhoneme[Number(id)] = ph;
      }
    }
  } else {
    const lines = text.split(/\r?\n/);
    for (const line of lines) {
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

export async function parseDictionaries(archive: ZipArchive, paths: string[]): Promise<{
  dictionary: Map<string, string[]>;
  vowels: Set<string>;
}> {
  const dictionary = new Map<string, string[]>();
  const vowels = new Set<string>(["a", "i", "u", "e", "o", "N", "A", "I", "U", "E", "O"]);

  for (const path of paths) {
    if (!archive.has(path)) continue;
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
        }
      }
      const entries = parsed.entries;
      if (Array.isArray(entries)) {
        for (const item of entries) {
          const obj = asObj(item);
          const grapheme = asStr(obj.grapheme);
          const ph = obj.phonemes;
          if (grapheme && Array.isArray(ph)) {
            dictionary.set(grapheme, ph.map(String).filter(Boolean));
          } else if (grapheme && typeof ph === "string") {
            dictionary.set(grapheme, ph.trim().split(/\s+/).filter(Boolean));
          }
        }
      }
    } else {
      // Tab-separated dictionary.txt: `grapheme\tph1 ph2`
      for (const raw of text.split(/\r?\n/)) {
        const line = raw.trim();
        if (!line || line.startsWith("#")) continue;
        const tab = line.indexOf("\t");
        if (tab > 0) {
          const grapheme = line.slice(0, tab).trim();
          const phs = line.slice(tab + 1).trim().split(/\s+/).filter(Boolean);
          if (grapheme && phs.length) dictionary.set(grapheme, phs);
        }
      }
    }
  }
  return { dictionary, vowels };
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

  const acousticPath =
    resolveRelative(archive, rootDir, asStr(rootCfg.acoustic)) ??
    findFirst(archive, ["acoustic.onnx", "dsmain/acoustic.onnx"]);
  if (!acousticPath) {
    throw new Error("Invalid DiffSinger voicebank: acoustic.onnx was not found.");
  }

  const linguisticPath =
    resolveRelative(archive, "dsdur", asStr(durCfg.linguistic)) ??
    resolveRelative(archive, "dspitch", asStr(pitchCfg.linguistic)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.linguistic)) ??
    findFirst(archive, ["dsdur/linguistic.onnx", "dspitch/linguistic.onnx", "dsvariance/linguistic.onnx", "linguistic.onnx"]);

  const durationPath =
    resolveRelative(archive, "dsdur", asStr(durCfg.dur)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.dur)) ??
    findFirst(archive, ["dsdur/dur.onnx", "dur.onnx"]);

  const pitchPath =
    resolveRelative(archive, "dspitch", asStr(pitchCfg.pitch)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.pitch)) ??
    findFirst(archive, ["dspitch/pitch.onnx", "pitch.onnx"]);

  const variancePath =
    resolveRelative(archive, "dsvariance", asStr(varCfg.variance)) ??
    resolveRelative(archive, rootDir, asStr(rootCfg.variance)) ??
    findFirst(archive, ["dsvariance/variance.onnx", "variance.onnx"]);

  // Bundled vocoder detection
  let vocoderPath =
    resolveRelative(archive, rootDir, asStr(rootCfg.vocoder)) ??
    findFirst(archive, ["dsvocoder/vocoder.onnx", "dsvocoder/model.onnx", "vocoder.onnx"]);
  if (vocoderPath && !vocoderPath.toLowerCase().endsWith(".onnx")) {
    // OpenUtau dsconfig sometimes points `vocoder` to a folder or YAML config.
    const vocDir = vocoderPath.endsWith(".yaml") ? vocoderPath.slice(0, vocoderPath.lastIndexOf("/")) : vocoderPath;
    const vocYamlPath = archive.has(`${vocDir}/vocoder.yaml`) ? `${vocDir}/vocoder.yaml` : archive.has(vocoderPath) ? vocoderPath : null;
    if (vocYamlPath && vocYamlPath.endsWith(".yaml")) {
      const vocCfg = asObj(parseYaml(await archive.readText(vocYamlPath)));
      sampleRate = asNum(vocCfg.sample_rate, sampleRate);
      hopSize = asNum(vocCfg.hop_size, hopSize);
      numMelBins = asNum(vocCfg.num_mel_bins, numMelBins);
      vocoderPath = resolveRelative(archive, vocDir, asStr(vocCfg.model)) ?? findFirst(archive, [`${vocDir}/model.onnx`, `${vocDir}/vocoder.onnx`]);
    } else {
      vocoderPath = findFirst(archive, [`${vocDir}/model.onnx`, `${vocDir}/vocoder.onnx`, "dsvocoder/vocoder.onnx"]);
    }
  } else {
    const vocYamlPath = findFirst(archive, ["dsvocoder/vocoder.yaml", "vocoder.yaml"]);
    if (vocYamlPath) {
      const vocCfg = asObj(parseYaml(await archive.readText(vocYamlPath)));
      sampleRate = asNum(vocCfg.sample_rate, sampleRate);
      hopSize = asNum(vocCfg.hop_size, hopSize);
      numMelBins = asNum(vocCfg.num_mel_bins, numMelBins);
      if (!vocoderPath) {
        const vocDir = vocYamlPath.includes("/") ? vocYamlPath.slice(0, vocYamlPath.lastIndexOf("/")) : "";
        vocoderPath = resolveRelative(archive, vocDir, asStr(vocCfg.model));
      }
    }
  }

  // External vocoder (raw .onnx or .zip containing vocoder.onnx + vocoder.yaml)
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
      let extModelPath: string | null = null;
      if (vocYamlPath) {
        const vocCfg = asObj(parseYaml(await vocZip.readText(vocYamlPath)));
        extSr = asNum(vocCfg.sample_rate, extSr);
        extHop = asNum(vocCfg.hop_size, extHop);
        extMel = asNum(vocCfg.num_mel_bins, extMel);
        extModelPath = resolveRelative(vocZip, "", asStr(vocCfg.model));
      }
      extModelPath ??= vocZip.list().find((e) => e.path.toLowerCase().endsWith(".onnx"))?.path ?? null;
      if (!extModelPath) {
        throw new Error("External vocoder ZIP does not contain an .onnx model.");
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

  const phonemesPath =
    resolveRelative(archive, rootDir, asStr(rootCfg.phonemes)) ??
    resolveRelative(archive, "dsdur", asStr(durCfg.phonemes));
  const { phonemeToId, idToPhoneme } = await parsePhonemeTable(archive, phonemesPath);

  const dictPaths = archive
    .list()
    .map((e) => e.path)
    .filter((p) => /(?:^|\/)(?:dsdict[^/]*\.ya?ml|dictionary[^/]*\.txt)$/i.test(p))
    .sort();
  const { dictionary, vowels } = await parseDictionaries(archive, dictPaths);

  const speakers: string[] = [];
  if (Array.isArray(rootCfg.speakers)) {
    for (const s of rootCfg.speakers) if (typeof s === "string" && s.trim()) speakers.push(s.trim());
  }

  const speakerEmbeddings = new Map<string, Float32Array>();
  for (const entry of archive.list()) {
    if (entry.path.toLowerCase().endsWith(".emb")) {
      const base = entry.path.split("/").at(-1)!.slice(0, -4);
      const raw = await archive.readBytes(entry.path);
      if (raw.byteLength >= 4 && raw.byteLength % 4 === 0) {
        const copy = new Uint8Array(raw.byteLength);
        copy.set(raw);
        speakerEmbeddings.set(base, new Float32Array(copy.buffer));
        if (!speakers.includes(base)) speakers.push(base);
      }
    }
  }

  const config: VoicebankConfig = {
    name,
    sampleRate,
    hopSize,
    numMelBins,
    frameHz: sampleRate / hopSize,
    acousticPath,
    linguisticPath,
    durationPath,
    pitchPath,
    variancePath,
    vocoderPath,
    phonemesPath,
    dictPaths,
    speakers,
    useKeyShiftEmbed: asBool(rootCfg.use_key_shift_embed),
    useSpeedEmbed: asBool(rootCfg.use_speed_embed),
    useEnergyEmbed: asBool(rootCfg.use_energy_embed),
    useBreathinessEmbed: asBool(rootCfg.use_breathiness_embed),
    useVoicingEmbed: asBool(rootCfg.use_voicing_embed),
    useTensionEmbed: asBool(rootCfg.use_tension_embed),
    useContinuousAcceleration: asBool(rootCfg.use_continuous_acceleration),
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
    dictionary,
    vowels,
    speakerEmbeddings,
    externalVocoder,
  };
}
