/** Full OpenUtau DiffSinger v2 WebGPU synthesis pipeline. */
import type * as OrtTypes from "onnxruntime-web/webgpu";
import { buildPhraseSequence } from "../phonemizer/index.ts";
import { resampleAudio } from "../resample.ts";
import { DeterministicRng, hashSeed } from "../rng.ts";
import { PARAM, type Rendered, type RenderRequest, type RenderTools } from "../types.ts";
import type { LoadedVoicebank } from "../voicebank.ts";
import type { WebGpuRuntime } from "../webgpu.ts";
import { buildBasePitchMidi, constantParam, midiToHz, sampleParamFrames } from "./curves.ts";
import { defaultTokenDurations, resolveTiming } from "./timing.ts";

export interface VoicebankSessions {
  key: string;
  vb: LoadedVoicebank;
  linguistic: OrtTypes.InferenceSession | null;
  duration: OrtTypes.InferenceSession | null;
  pitch: OrtTypes.InferenceSession | null;
  variance: OrtTypes.InferenceSession | null;
  acoustic: OrtTypes.InferenceSession;
  vocoder: OrtTypes.InferenceSession;
  dispose(): Promise<void>;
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
  const loadOpt = async (path: string | null) => {
    if (!path) return null;
    checkAborted(tools.signal);
    return runtime.createSession(await archive.readBytes(path));
  };

  tools.progress(0.05);
  const linguistic = await loadOpt(config.linguisticPath);
  const duration = await loadOpt(config.durationPath);
  tools.progress(0.12);
  const pitch = await loadOpt(config.pitchPath);
  const variance = await loadOpt(config.variancePath);
  tools.progress(0.18);
  checkAborted(tools.signal);
  const acoustic = await runtime.createSession(await archive.readBytes(config.acousticPath));
  tools.progress(0.24);
  checkAborted(tools.signal);
  const vocoderBytes = externalVocoder ? externalVocoder.bytes : await archive.readBytes(config.vocoderPath!);
  const vocoder = await runtime.createSession(vocoderBytes);
  tools.progress(0.3);

  return {
    key,
    vb,
    linguistic,
    duration,
    pitch,
    variance,
    acoustic,
    vocoder,
    async dispose() {
      const all = [linguistic, duration, pitch, variance, acoustic, vocoder].filter(
        (s): s is OrtTypes.InferenceSession => s !== null,
      );
      await Promise.allSettled(all.map((s) => s.release()));
    },
  };
}

/** Picks the first output tensor matching any candidate name, or falls back to the first output. */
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

function resolveSpeakerEmbed(vb: LoadedVoicebank, speaker: string | null | undefined, frames: number): Float32Array | null {
  if (vb.speakerEmbeddings.size === 0) return null;
  const emb =
    (speaker && vb.speakerEmbeddings.get(speaker)) ||
    vb.speakerEmbeddings.values().next().value;
  if (!emb) return null;
  const dim = emb.length;
  const tiled = new Float32Array(frames * dim);
  for (let f = 0; f < frames; f++) tiled.set(emb, f * dim);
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
  const depth = Math.max(0, Math.min(1, constantParam(request.parameters, PARAM.DEPTH, 1.0)));
  const velocityMean = constantParam(request.parameters, PARAM.VELOCITY, 1.0);

  // 1. Phonemize notes into OpenUtau word/phoneme sequence
  const seq = buildPhraseSequence(request.notes, request.sample_rate, config.frameHz, vb);
  const numTokens = seq.tokens.length;
  const numWords = seq.wordDiv.length;
  tools.progress(0.35);

  // 2. Linguistic encoder (optional v2)
  let encoderOut: OrtTypes.Tensor | null = null;
  let xMasks: OrtTypes.Tensor | null = null;
  if (sessions.linguistic) {
    checkAborted(tools.signal);
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.linguistic.inputNames);
    if (names.has("tokens")) feeds.tokens = new ort.Tensor("int64", seq.tokenIds, [1, numTokens]);
    if (names.has("word_div")) feeds.word_div = new ort.Tensor("int64", seq.wordDiv, [1, numWords]);
    if (names.has("word_dur")) feeds.word_dur = new ort.Tensor("int64", seq.wordDurFrames, [1, numWords]);
    if (names.has("languages")) feeds.languages = new ort.Tensor("int64", new BigInt64Array(numTokens), [1, numTokens]);

    const res = await sessions.linguistic.run(feeds);
    encoderOut = res.encoder_out ?? pickOutput(res, ["encoder_out"]);
    xMasks = res.x_masks ?? null;
  }
  tools.progress(0.45);

  // 3. Duration predictor (optional v2) -> apply §31.16 phoneme_offsets
  let predictedDurSec = defaultTokenDurations(seq, velocityMean);
  if (sessions.duration) {
    checkAborted(tools.signal);
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.duration.inputNames);
    if (names.has("tokens")) feeds.tokens = new ort.Tensor("int64", seq.tokenIds, [1, numTokens]);
    if (names.has("encoder_out") && encoderOut) feeds.encoder_out = encoderOut;
    if (names.has("x_masks") && xMasks) feeds.x_masks = xMasks;
    if (names.has("word_div")) feeds.word_div = new ort.Tensor("int64", seq.wordDiv, [1, numWords]);
    if (names.has("word_dur")) feeds.word_dur = new ort.Tensor("int64", seq.wordDurFrames, [1, numWords]);
    if (names.has("ph_midi")) {
      const phMidi = new BigInt64Array(numTokens);
      for (let i = 0; i < numTokens; i++) {
        const nIdx = seq.tokenNote[i];
        phMidi[i] = BigInt(Math.round(nIdx >= 0 ? request.notes[nIdx].pitch : seq.noteMidi[0] ?? 60));
      }
      feeds.ph_midi = new ort.Tensor("int64", phMidi, [1, numTokens]);
    }
    if (names.has("spk_embed")) {
      const spk = resolveSpeakerEmbed(vb, request.state?.speaker, numTokens);
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, numTokens, spk.length / numTokens]);
    }

    const res = await sessions.duration.run(feeds);
    const durTensor = pickOutput(res, ["ph_dur", "durations", "dur"]);
    const raw = durTensor.data as Float32Array;
    if (raw.length === numTokens) {
      predictedDurSec = new Float32Array(numTokens);
      // OpenUtau dur.onnx outputs phoneme durations in seconds (or frames if values > 5).
      const looksLikeFrames = raw.some((v) => v > 5);
      for (let i = 0; i < numTokens; i++) {
        const v = Number.isFinite(raw[i]) ? Math.max(0.005, raw[i]) : 0.05;
        predictedDurSec[i] = looksLikeFrames ? v / config.frameHz : v;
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
  tools.progress(0.55);

  // 4. Pitch predictor + user pitch_curve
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
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.pitch.inputNames);
    if (names.has("encoder_out") && encoderOut) feeds.encoder_out = encoderOut;
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", timing.tokenDurFrames, [1, numTokens]);
    if (names.has("note_midi")) feeds.note_midi = new ort.Tensor("float32", seq.noteMidi, [1, numWords]);
    if (names.has("note_rest")) feeds.note_rest = new ort.Tensor("bool", BooleanArray(seq.noteRest), [1, numWords]);
    if (names.has("note_dur")) feeds.note_dur = new ort.Tensor("int64", seq.wordDurFrames, [1, numWords]);
    if (names.has("pitch")) feeds.pitch = new ort.Tensor("float32", baseMidi, [1, T]);
    if (names.has("expr")) feeds.expr = new ort.Tensor("float32", new Float32Array(T).fill(1.0), [1, T]);
    if (names.has("retake")) feeds.retake = new ort.Tensor("bool", new Uint8Array(T).fill(1), [1, T]);
    if (names.has("steps")) feeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(steps)]), []);
    if (names.has("speedup")) feeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(Math.max(1, Math.round(1000 / steps)))]), []);
    if (names.has("spk_embed")) {
      const spk = resolveSpeakerEmbed(vb, request.state?.speaker, T);
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, T, spk.length / T]);
    }
    const res = await sessions.pitch.run(feeds);
    const pred = pickOutput(res, ["pitch_pred", "f0_pred", "pitch"]).data as Float32Array;
    if (pred.length === T) {
      for (let f = 0; f < T; f++) {
        const p = Number.isFinite(pred[f]) ? pred[f] : baseMidi[f];
        // Apply user's authored pitch_curve delta on top of predicted contour.
        f0Midi[f] = p + (hasUserBend[f] ? bendSemitones[f] : 0);
      }
    }
  }
  const f0Hz = midiToHz(f0Midi);
  tools.progress(0.65);

  // 5. Variance predictor + user expression parameter lanes
  const genderLane = sampleParamFrames(request.parameters, PARAM.GENDER, 0.0, T, timing.originSec, config.frameHz);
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
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.variance.inputNames);
    if (names.has("encoder_out") && encoderOut) feeds.encoder_out = encoderOut;
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", timing.tokenDurFrames, [1, numTokens]);
    if (names.has("pitch")) feeds.pitch = new ort.Tensor("float32", f0Midi, [1, T]);
    if (names.has("energy")) feeds.energy = new ort.Tensor("float32", energy, [1, T]);
    if (names.has("breathiness")) feeds.breathiness = new ort.Tensor("float32", breathiness, [1, T]);
    if (names.has("voicing")) feeds.voicing = new ort.Tensor("float32", voicing, [1, T]);
    if (names.has("tension")) feeds.tension = new ort.Tensor("float32", tension, [1, T]);
    if (names.has("retake")) {
      const k = [config.predictEnergy, config.predictBreathiness, config.predictVoicing, config.predictTension].filter(Boolean).length || 1;
      feeds.retake = new ort.Tensor("bool", new Uint8Array(T * k).fill(1), [1, T, k]);
    }
    if (names.has("steps")) feeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(steps)]), []);
    if (names.has("spk_embed")) {
      const spk = resolveSpeakerEmbed(vb, request.state?.speaker, T);
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, T, spk.length / T]);
    }
    const res = await sessions.variance.run(feeds);
    if (res.energy_pred) energy = Float32Array.from(res.energy_pred.data as Float32Array);
    if (res.breathiness_pred) breathiness = Float32Array.from(res.breathiness_pred.data as Float32Array);
    if (res.voicing_pred) voicing = Float32Array.from(res.voicing_pred.data as Float32Array);
    if (res.tension_pred) tension = Float32Array.from(res.tension_pred.data as Float32Array);
  }

  // Apply user variance offsets (scaled into typical DiffSinger variance ranges).
  for (let f = 0; f < T; f++) {
    energy[f] += energyOffset[f] * 12;
    breathiness[f] += breathOffset[f] * 12;
    voicing[f] += voicingOffset[f] * 12;
    tension[f] += tensionOffset[f] * 10;
  }
  tools.progress(0.72);

  // 6. Acoustic model (WebGPU) -> Mel spectrogram [1, T, numMelBins]
  checkAborted(tools.signal);
  const acousticFeeds: Record<string, OrtTypes.Tensor> = {};
  const aNames = new Set(sessions.acoustic.inputNames);
  if (aNames.has("tokens")) acousticFeeds.tokens = new ort.Tensor("int64", seq.tokenIds, [1, numTokens]);
  if (aNames.has("durations")) acousticFeeds.durations = new ort.Tensor("int64", timing.tokenDurFrames, [1, numTokens]);
  if (aNames.has("f0")) acousticFeeds.f0 = new ort.Tensor("float32", f0Hz, [1, T]);
  if (aNames.has("pitch")) acousticFeeds.pitch = new ort.Tensor("float32", f0Midi, [1, T]);
  if (aNames.has("gender")) acousticFeeds.gender = new ort.Tensor("float32", genderLane, [1, T]);
  if (aNames.has("velocity")) acousticFeeds.velocity = new ort.Tensor("float32", velocityLane, [1, T]);
  if (aNames.has("energy")) acousticFeeds.energy = new ort.Tensor("float32", energy, [1, T]);
  if (aNames.has("breathiness")) acousticFeeds.breathiness = new ort.Tensor("float32", breathiness, [1, T]);
  if (aNames.has("voicing")) acousticFeeds.voicing = new ort.Tensor("float32", voicing, [1, T]);
  if (aNames.has("tension")) acousticFeeds.tension = new ort.Tensor("float32", tension, [1, T]);
  if (aNames.has("steps")) acousticFeeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(steps)]), []);
  if (aNames.has("speedup")) {
    acousticFeeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(Math.max(1, Math.round(1000 / steps)))]), []);
  }
  if (aNames.has("depth")) acousticFeeds.depth = new ort.Tensor("float32", Float32Array.from([depth]), []);
  if (aNames.has("noise")) {
    acousticFeeds.noise = new ort.Tensor("float32", rng.fillNormal(new Float32Array(T * config.numMelBins)), [1, T, config.numMelBins]);
  }
  if (aNames.has("spk_embed")) {
    const spk = resolveSpeakerEmbed(vb, request.state?.speaker, T);
    if (spk) acousticFeeds.spk_embed = new ort.Tensor("float32", spk, [1, T, spk.length / T]);
  }

  const acousticOut = await sessions.acoustic.run(acousticFeeds);
  const mel = pickOutput(acousticOut, ["mel", "mel_out"]);
  tools.progress(0.86);

  // 7. Vocoder (WebGPU) -> PCM waveform
  checkAborted(tools.signal);
  const vocFeeds: Record<string, OrtTypes.Tensor> = {};
  const vNames = new Set(sessions.vocoder.inputNames);
  if (vNames.has("mel")) vocFeeds.mel = mel;
  if (vNames.has("f0")) vocFeeds.f0 = new ort.Tensor("float32", f0Hz, [1, T]);

  const vocOut = await sessions.vocoder.run(vocFeeds);
  const waveTensor = pickOutput(vocOut, ["waveform", "audio", "wav"]);
  const rawWave = Float32Array.from(waveTensor.data as Float32Array);

  // Sanitize non-finite samples and resample to request.sample_rate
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

function BooleanArray(src: Uint8Array): Uint8Array {
  return src;
}
