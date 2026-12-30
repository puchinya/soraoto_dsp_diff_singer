/** Full OpenUtau DiffSinger v2 WebGPU synthesis pipeline. */
import type * as OrtTypes from "onnxruntime-web/webgpu";
import { buildPhraseSequence } from "../phonemizer/index.ts";
import { resampleAudio } from "../resample.ts";
import { DeterministicRng, hashSeed } from "../rng.ts";
import { PARAM, type Rendered, type RenderRequest, type RenderTools } from "../types.ts";
import type { LoadedVoicebank, ModuleEmbeddings } from "../voicebank.ts";
import type { WebGpuRuntime } from "../webgpu.ts";
import { buildBasePitchMidi, constantParam, midiToHz, sampleParamFrames } from "./curves.ts";
import { defaultTokenDurations, resolveTiming } from "./timing.ts";

export interface VoicebankSessions {
  key: string;
  vb: LoadedVoicebank;
  linguisticDur: OrtTypes.InferenceSession | null;
  linguisticPitch: OrtTypes.InferenceSession | null;
  linguisticVariance: OrtTypes.InferenceSession | null;
  duration: OrtTypes.InferenceSession | null;
  pitch: OrtTypes.InferenceSession | null;
  variance: OrtTypes.InferenceSession | null;
  acoustic: OrtTypes.InferenceSession;
  vocoder: OrtTypes.InferenceSession;
  dispose(): Promise<void>;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Largest integer divisor of 1000 that is <= floor(1000 / steps), matching OpenUtau legacy speedup. */
export function legacySpeedupForSteps(steps: number, maxSteps = 1000): number {
  let speedup = Math.max(1, Math.floor(maxSteps / Math.max(1, steps)));
  while (speedup > 1 && maxSteps % speedup !== 0) speedup--;
  return speedup;
}

function checkAborted(signal: AbortSignal) {
  if (signal.aborted) {
    throw signal.reason instanceof Error ? signal.reason : new Error("Render cancelled");
  }
}

export async function createVoicebankSessions(
  runtime: WebGpuRuntime,
  key: string,
  vb: LoadedVoicebank,
  tools: RenderTools,
): Promise<VoicebankSessions> {
  const { config, archive, externalVocoder } = vb;
  const loadedByPath = new Map<string, OrtTypes.InferenceSession>();

  const loadOpt = async (path: string | null) => {
    if (!path) return null;
    const existing = loadedByPath.get(path);
    if (existing) return existing;
    checkAborted(tools.signal);
    const session = await runtime.createSession(await archive.readBytes(path));
    loadedByPath.set(path, session);
    return session;
  };

  tools.progress(0.04);
  const linguisticDur = await loadOpt(config.linguisticDurPath);
  const duration = await loadOpt(config.durationPath);
  tools.progress(0.1);
  const linguisticPitch = await loadOpt(config.linguisticPitchPath);
  const pitch = await loadOpt(config.pitchPath);
  tools.progress(0.16);
  const linguisticVariance = await loadOpt(config.linguisticVariancePath);
  const variance = await loadOpt(config.variancePath);
  tools.progress(0.22);
  checkAborted(tools.signal);
  const acoustic = await runtime.createSession(await archive.readBytes(config.acousticPath));
  loadedByPath.set(config.acousticPath, acoustic);
  tools.progress(0.28);
  checkAborted(tools.signal);
  const vocoderBytes = externalVocoder ? externalVocoder.bytes : await archive.readBytes(config.vocoderPath!);
  const vocoder = await runtime.createSession(vocoderBytes);
  tools.progress(0.32);

  const uniqueSessions = [...new Set([...loadedByPath.values(), vocoder])];

  return {
    key,
    vb,
    linguisticDur,
    linguisticPitch,
    linguisticVariance,
    duration,
    pitch,
    variance,
    acoustic,
    vocoder,
    async dispose() {
      await Promise.allSettled(uniqueSessions.map((s) => s.release()));
    },
  };
}

function pickOutput(
  outputs: OrtTypes.InferenceSession.OnnxValueMapType,
  candidates: string[],
): OrtTypes.Tensor {
  for (const name of candidates) {
    if (name in outputs) return outputs[name];
  }
  const firstKey = Object.keys(outputs)[0];
  if (!firstKey) throw new Error("ONNX model returned no outputs");
  return outputs[firstKey];
}

function resolveSpeakerEmbed(
  vb: LoadedVoicebank,
  module: keyof ModuleEmbeddings,
  speaker: string | null | undefined,
  length: number,
): Float32Array | null {
  const table = vb.moduleEmbeddings[module].size > 0 ? vb.moduleEmbeddings[module] : vb.moduleEmbeddings.acoustic;
  if (table.size === 0) return null;
  const emb = (speaker && table.get(speaker)) || table.values().next().value;
  if (!emb) return null;
  const dim = emb.length;
  const tiled = new Float32Array(length * dim);
  for (let i = 0; i < length; i++) tiled.set(emb, i * dim);
  return tiled;
}

export async function synthesizePhrase(
  runtime: WebGpuRuntime,
  sessions: VoicebankSessions,
  request: RenderRequest,
  tools: RenderTools,
): Promise<Rendered> {
  const { ort } = runtime;
  const { vb } = sessions;
  const { config } = vb;

  if (request.notes.length === 0 || request.length <= 0) {
    tools.progress(1);
    return { audio: [new Float32Array(Math.max(1, request.length))], lead: 0, phonemes: [] };
  }

  checkAborted(tools.signal);
  const seed = hashSeed(
    JSON.stringify({ notes: request.notes, parameters: request.parameters, state: request.state }),
    Number(request.state?.seed ?? 0),
  );
  const rng = new DeterministicRng(seed);

  const steps = Math.max(1, Math.min(100, Math.round(constantParam(request.parameters, PARAM.STEPS, 20))));
  const depthParam = Math.max(0, Math.min(1, constantParam(request.parameters, PARAM.DEPTH, 1.0)));
  const effectiveDepth = Math.min(config.maxDepth, depthParam * config.maxDepth);
  const velocityMean = constantParam(request.parameters, PARAM.VELOCITY, 1.0);

  // 1. Phonemize notes into OpenUtau word/phoneme sequence
  const seq = buildPhraseSequence(request.notes, request.sample_rate, config.frameHz, vb);
  const numTokens = seq.tokens.length;
  const numWords = seq.wordDiv.length;
  tools.progress(0.36);

  // 2. Duration linguistic encoder + Duration predictor -> apply §31.16 phoneme_offsets
  let durEncoderOut: OrtTypes.Tensor | null = null;
  let durMasks: OrtTypes.Tensor | null = null;
  if (sessions.linguisticDur && sessions.duration) {
    checkAborted(tools.signal);
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.linguisticDur.inputNames);
    if (names.has("tokens")) feeds.tokens = new ort.Tensor("int64", seq.varianceTokenIds, [1, numTokens]);
    if (names.has("languages")) feeds.languages = new ort.Tensor("int64", seq.languageIds, [1, numTokens]);
    if (names.has("word_div")) feeds.word_div = new ort.Tensor("int64", seq.wordDiv, [1, numWords]);
    if (names.has("word_dur")) feeds.word_dur = new ort.Tensor("int64", seq.wordDurFrames, [1, numWords]);
    const res = await sessions.linguisticDur.run(feeds);
    durEncoderOut = res.encoder_out ?? pickOutput(res, ["encoder_out"]);
    durMasks = res.x_masks ?? null;
  }
  tools.progress(0.42);

  let predictedDurSec = defaultTokenDurations(seq, velocityMean);
  if (sessions.duration) {
    checkAborted(tools.signal);
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.duration.inputNames);
    if (names.has("tokens")) feeds.tokens = new ort.Tensor("int64", seq.varianceTokenIds, [1, numTokens]);
    if (names.has("encoder_out") && durEncoderOut) feeds.encoder_out = durEncoderOut;
    if (names.has("x_masks") && durMasks) feeds.x_masks = durMasks;
    if (names.has("word_div")) feeds.word_div = new ort.Tensor("int64", seq.wordDiv, [1, numWords]);
    if (names.has("word_dur")) feeds.word_dur = new ort.Tensor("int64", seq.wordDurFrames, [1, numWords]);
    if (names.has("ph_midi")) {
      feeds.ph_midi = new ort.Tensor("int64", seq.phMidi, [1, numTokens]);
    }
    if (names.has("spk_embed")) {
      const spk = resolveSpeakerEmbed(vb, "dur", request.state?.speaker, numTokens);
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, numTokens, spk.length / numTokens]);
    }
    const res = await sessions.duration.run(feeds);
    const durTensor = pickOutput(res, ["ph_dur_pred", "ph_dur", "durations", "dur"]);
    const raw = durTensor.data as Float32Array;
    if (raw.length === numTokens) {
      // OpenUtau DiffSingerBasePhonemizer alignment: dur.onnx returns frame durations per token
      // grouped by [SP, C0], [V0, C1], ...; normalize non-rest words to wordDurSec and scale consonants by velocity.
      predictedDurSec = new Float32Array(numTokens);
      const velScale = Math.max(0.25, velocityMean);
      let tok = 0;
      for (let w = 0; w < numWords; w++) {
        const div = Number(seq.wordDiv[w]);
        const wordSpanSec = seq.wordDurSec[w];
        let rawSum = 0;
        for (let k = 0; k < div; k++) {
          const v = Number.isFinite(raw[tok + k]) ? Math.max(0.5, raw[tok + k]) : 4.0;
          rawSum += v;
        }
        for (let k = 0; k < div; k++) {
          const v = Number.isFinite(raw[tok + k]) ? Math.max(0.5, raw[tok + k]) : 4.0;
          const nIdx = seq.tokenNote[tok + k];
          const isCons = nIdx >= 0 && seq.tokenIndexInNote[tok + k] < seq.notePhonemes[nIdx].consonantCount;
          if (seq.noteRest[w]) {
            // Leading / inter-note SP word: keep predicted consonant frame duration directly (scaled by velocity).
            const sec = v / config.frameHz;
            predictedDurSec[tok + k] = isCons ? sec / velScale : sec;
          } else {
            // Vowel+next-consonant word: OpenUtau stretch() scales the group proportionally to wordSpanSec.
            const sec = (v / Math.max(1e-6, rawSum)) * wordSpanSec;
            predictedDurSec[tok + k] = isCons ? sec / velScale : sec;
          }
        }
        tok += div;
      }
    }
  }

  const timing = resolveTiming(
    request.notes,
    seq,
    predictedDurSec,
    request.sample_rate,
    config.frameHz,
    request.length,
  );
  const T = timing.totalFrames;
  const numOutTokens = timing.tokens.length;
  const numOutWords = timing.wordDiv.length;
  tools.progress(0.5);

  // Helper to run ph_dur-based linguistic encoder (pitch / variance) using post-timing active tokens
  const runFrameLinguistic = async (session: OrtTypes.InferenceSession) => {
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(session.inputNames);
    if (names.has("tokens")) feeds.tokens = new ort.Tensor("int64", timing.varianceTokenIds, [1, numOutTokens]);
    if (names.has("languages")) feeds.languages = new ort.Tensor("int64", timing.languageIds, [1, numOutTokens]);
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", timing.tokenDurFrames, [1, numOutTokens]);
    if (names.has("word_div")) feeds.word_div = new ort.Tensor("int64", timing.wordDiv, [1, numOutWords]);
    if (names.has("word_dur")) feeds.word_dur = new ort.Tensor("int64", timing.wordDurFrames, [1, numOutWords]);
    const res = await session.run(feeds);
    return res.encoder_out ?? pickOutput(res, ["encoder_out"]);
  };

  // 3. Pitch predictor + user pitch_curve
  const { midi: baseMidi, bendSemitones, hasUserBend } = buildBasePitchMidi(
    request.notes,
    T,
    timing.originSec,
    config.frameHz,
    request.sample_rate,
  );
  let f0Midi = baseMidi.slice();

  if (sessions.pitch) {
    checkAborted(tools.signal);
    const pitchEnc = sessions.linguisticPitch ? await runFrameLinguistic(sessions.linguisticPitch) : durEncoderOut;
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.pitch.inputNames);
    const numNoteSegs = timing.noteDurFrames.length;
    if (names.has("encoder_out") && pitchEnc) feeds.encoder_out = pitchEnc;
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", timing.tokenDurFrames, [1, numOutTokens]);
    if (names.has("note_midi")) feeds.note_midi = new ort.Tensor("float32", timing.noteMidi, [1, numNoteSegs]);
    if (names.has("note_rest")) feeds.note_rest = new ort.Tensor("bool", timing.noteRest, [1, numNoteSegs]);
    if (names.has("note_dur")) feeds.note_dur = new ort.Tensor("int64", timing.noteDurFrames, [1, numNoteSegs]);
    if (names.has("pitch")) feeds.pitch = new ort.Tensor("float32", baseMidi, [1, T]);
    if (names.has("expr")) feeds.expr = new ort.Tensor("float32", new Float32Array(T).fill(1.0), [1, T]);
    if (names.has("retake")) feeds.retake = new ort.Tensor("bool", new Uint8Array(T).fill(1), [1, T]);
    const pitchSteps = Math.max(1, Math.min(20, Math.round(steps / 2)));
    if (names.has("steps")) feeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(pitchSteps)]), []);
    if (names.has("speedup")) {
      feeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(legacySpeedupForSteps(pitchSteps))]), []);
    }
    if (names.has("spk_embed")) {
      const spk = resolveSpeakerEmbed(vb, "pitch", request.state?.speaker, T);
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, T, spk.length / T]);
    }
    const res = await sessions.pitch.run(feeds);
    const pred = pickOutput(res, ["pitch_pred", "f0_pred", "pitch"]).data as Float32Array;
    if (pred.length === T) {
      // Detect whether model outputs absolute MIDI (~24..108) or delta from baseMidi (~-12..12).
      let meanAbs = 0;
      for (let f = 0; f < T; f++) meanAbs += Math.abs(pred[f]);
      const isDelta = meanAbs / T < 20;
      for (let f = 0; f < T; f++) {
        const p = Number.isFinite(pred[f]) ? (isDelta ? baseMidi[f] + pred[f] : pred[f]) : baseMidi[f];
        f0Midi[f] = p + (hasUserBend[f] ? bendSemitones[f] : 0);
      }
    }
  }
  const f0Hz = midiToHz(f0Midi);
  tools.progress(0.62);

  // 4. Variance predictor + user expression parameter lanes
  const rawGenderLane = sampleParamFrames(request.parameters, PARAM.GENDER, 0.0, T, timing.originSec, config.frameHz);
  const genderLane = new Float32Array(T);
  const [minShift, maxShift] = config.keyShiftRange;
  for (let f = 0; f < T; f++) {
    const g = clamp(rawGenderLane[f], -1.0, 1.0);
    if (g < 0 && minShift === 0) genderLane[f] = 0;
    else if (g > 0 && maxShift === 0) genderLane[f] = 0;
    else genderLane[f] = g;
  }
  const velocityLane = sampleParamFrames(request.parameters, PARAM.VELOCITY, 1.0, T, timing.originSec, config.frameHz);
  const breathOffset = sampleParamFrames(request.parameters, PARAM.BREATHINESS, 0.0, T, timing.originSec, config.frameHz);
  const tensionOffset = sampleParamFrames(request.parameters, PARAM.TENSION, 0.0, T, timing.originSec, config.frameHz);
  const energyOffset = sampleParamFrames(request.parameters, PARAM.ENERGY, 0.0, T, timing.originSec, config.frameHz);
  const voicingOffset = sampleParamFrames(request.parameters, PARAM.VOICING, 0.0, T, timing.originSec, config.frameHz);

  let energy = new Float32Array(T);
  let breathiness = new Float32Array(T);
  let voicing = new Float32Array(T);
  let tension = new Float32Array(T);

  if (sessions.variance) {
    checkAborted(tools.signal);
    const varEnc = sessions.linguisticVariance ? await runFrameLinguistic(sessions.linguisticVariance) : durEncoderOut;
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.variance.inputNames);
    if (names.has("encoder_out") && varEnc) feeds.encoder_out = varEnc;
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", timing.tokenDurFrames, [1, numOutTokens]);
    if (names.has("pitch")) feeds.pitch = new ort.Tensor("float32", f0Midi, [1, T]);
    if (names.has("energy")) feeds.energy = new ort.Tensor("float32", energy, [1, T]);
    if (names.has("breathiness")) feeds.breathiness = new ort.Tensor("float32", breathiness, [1, T]);
    if (names.has("voicing")) feeds.voicing = new ort.Tensor("float32", voicing, [1, T]);
    if (names.has("tension")) feeds.tension = new ort.Tensor("float32", tension, [1, T]);
    if (names.has("retake")) {
      const k =
        [names.has("energy"), names.has("breathiness"), names.has("voicing"), names.has("tension")].filter(Boolean).length || 1;
      feeds.retake = new ort.Tensor("bool", new Uint8Array(T * k).fill(1), [1, T, k]);
    }
    if (names.has("steps")) feeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(steps)]), []);
    if (names.has("speedup")) {
      feeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(legacySpeedupForSteps(steps))]), []);
    }
    if (names.has("spk_embed")) {
      const spk = resolveSpeakerEmbed(vb, "variance", request.state?.speaker, T);
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, T, spk.length / T]);
    }
    const res = await sessions.variance.run(feeds);
    if (res.energy_pred) energy = Float32Array.from(res.energy_pred.data as Float32Array);
    if (res.breathiness_pred) breathiness = Float32Array.from(res.breathiness_pred.data as Float32Array);
    if (res.voicing_pred) voicing = Float32Array.from(res.voicing_pred.data as Float32Array);
    if (res.tension_pred) tension = Float32Array.from(res.tension_pred.data as Float32Array);
  }

  // OpenUtau DiffSingerUtils.ApplyVarianceDelta ranges:
  // energy/breathiness/voicing in [-96, 0] (+-12 dB user delta), tension in [-10, 10] (+-5 user delta).
  for (let f = 0; f < T; f++) {
    energy[f] = clamp(energy[f] + energyOffset[f] * 12, -96, 0);
    breathiness[f] = clamp(breathiness[f] + breathOffset[f] * 12, -96, 0);
    voicing[f] = clamp(voicing[f] + voicingOffset[f] * 12, -96, 0);
    tension[f] = clamp(tension[f] + tensionOffset[f] * 5, -10, 10);
  }
  tools.progress(0.72);

  // 5. Acoustic model (WebGPU) -> Mel spectrogram [1, T, numMelBins]
  checkAborted(tools.signal);
  const acousticFeeds: Record<string, OrtTypes.Tensor> = {};
  const aNames = new Set(sessions.acoustic.inputNames);
  if (aNames.has("tokens")) acousticFeeds.tokens = new ort.Tensor("int64", timing.tokenIds, [1, numOutTokens]);
  if (aNames.has("languages")) acousticFeeds.languages = new ort.Tensor("int64", timing.languageIds, [1, numOutTokens]);
  if (aNames.has("durations")) acousticFeeds.durations = new ort.Tensor("int64", timing.tokenDurFrames, [1, numOutTokens]);
  if (aNames.has("f0")) acousticFeeds.f0 = new ort.Tensor("float32", f0Hz, [1, T]);
  if (aNames.has("pitch")) acousticFeeds.pitch = new ort.Tensor("float32", f0Midi, [1, T]);
  if (aNames.has("gender")) acousticFeeds.gender = new ort.Tensor("float32", genderLane, [1, T]);
  if (aNames.has("velocity")) acousticFeeds.velocity = new ort.Tensor("float32", velocityLane, [1, T]);
  if (aNames.has("energy")) acousticFeeds.energy = new ort.Tensor("float32", energy, [1, T]);
  if (aNames.has("breathiness")) acousticFeeds.breathiness = new ort.Tensor("float32", breathiness, [1, T]);
  if (aNames.has("voicing")) acousticFeeds.voicing = new ort.Tensor("float32", voicing, [1, T]);
  if (aNames.has("tension")) acousticFeeds.tension = new ort.Tensor("float32", tension, [1, T]);
  if (config.useContinuousAcceleration || aNames.has("steps")) {
    if (aNames.has("steps")) acousticFeeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(steps)]), []);
    if (aNames.has("depth")) acousticFeeds.depth = new ort.Tensor("float32", Float32Array.from([effectiveDepth]), []);
  } else {
    if (aNames.has("depth")) {
      const rawIntDepth = Math.max(1, Math.round(effectiveDepth * 1000));
      const speedup = Math.max(1, Math.floor(rawIntDepth / steps));
      const alignedDepth = Math.max(speedup, Math.floor(rawIntDepth / speedup) * speedup);
      acousticFeeds.depth = new ort.Tensor("int64", BigInt64Array.from([BigInt(alignedDepth)]), []);
      if (aNames.has("speedup")) acousticFeeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(speedup)]), []);
    } else if (aNames.has("speedup")) {
      acousticFeeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(legacySpeedupForSteps(steps))]), []);
    }
  }
  if (aNames.has("noise")) {
    acousticFeeds.noise = new ort.Tensor("float32", rng.fillNormal(new Float32Array(T * config.numMelBins)), [1, T, config.numMelBins]);
  }
  if (aNames.has("spk_embed")) {
    const spk = resolveSpeakerEmbed(vb, "acoustic", request.state?.speaker, T);
    if (spk) acousticFeeds.spk_embed = new ort.Tensor("float32", spk, [1, T, spk.length / T]);
  }

  const acousticOut = await sessions.acoustic.run(acousticFeeds);
  let mel = pickOutput(acousticOut, ["mel", "mel_out"]);
  if (config.acousticMelBase !== config.vocoderMelBase) {
    // OpenUtau DiffSingerRenderer mel base conversion (e <-> 10)
    const factor = config.vocoderMelBase === "e" ? 2.30259 : 0.434294;
    const src = mel.data as Float32Array;
    const converted = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) converted[i] = src[i] * factor;
    mel = new ort.Tensor("float32", converted, mel.dims);
  }
  tools.progress(0.86);

  // 6. Vocoder (WebGPU) -> PCM waveform
  checkAborted(tools.signal);
  const vocFeeds: Record<string, OrtTypes.Tensor> = {};
  const vNames = new Set(sessions.vocoder.inputNames);
  if (vNames.has("mel")) vocFeeds.mel = mel;
  if (vNames.has("f0")) vocFeeds.f0 = new ort.Tensor("float32", f0Hz, [1, T]);

  const vocOut = await sessions.vocoder.run(vocFeeds);
  const waveTensor = pickOutput(vocOut, ["waveform", "audio", "wav"]);
  const rawWave = Float32Array.from(waveTensor.data as Float32Array);

  for (let i = 0; i < rawWave.length; i++) {
    if (!Number.isFinite(rawWave[i])) rawWave[i] = 0;
  }
  const audio = resampleAudio(rawWave, config.sampleRate, request.sample_rate);
  tools.progress(1);

  return {
    audio: [audio],
    lead: timing.leadSamples,
    phonemes: timing.phonemes,
  };
}
