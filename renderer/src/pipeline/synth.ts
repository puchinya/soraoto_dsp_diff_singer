/** Full OpenUtau DiffSinger v2 WebGPU synthesis pipeline. */
import type * as OrtTypes from "onnxruntime-web/webgpu";
import { buildPhraseSequence, preparePhraseLanguages } from "../phonemizer/index.ts";
import { resampleAudio } from "../resample.ts";
import { DeterministicRng, hashSeed } from "../rng.ts";
import { LANGUAGE_ENUM, PARAM, type Rendered, type RenderRequest, type RenderTools } from "../types.ts";
import type { LoadedVoicebank, ModuleEmbeddings } from "../voicebank.ts";
import type { WebGpuRuntime } from "../webgpu.ts";
import {
  buildBasePitchMidi,
  constantParam,
  midiToHz,
  resamplePaddedCurve,
  sampleParamFrames,
  scaleOpenUtauGender,
} from "./curves.ts";
import { defaultTokenDurations, resolveTiming, type ResolvedTiming } from "./timing.ts";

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

function lookupSpeakerPair(
  vb: LoadedVoicebank,
  module: keyof ModuleEmbeddings,
  speakerA: string | null | undefined,
  speakerB: string | null | undefined,
): { a: Float32Array; b: Float32Array | null } | null {
  const table = vb.moduleEmbeddings[module].size > 0 ? vb.moduleEmbeddings[module] : vb.moduleEmbeddings.acoustic;
  if (table.size === 0) return null;
  const a = (speakerA && table.get(speakerA)) || table.values().next().value;
  if (!a) return null;
  const b = (speakerB && table.get(speakerB)) || null;
  return { a, b };
}

/** Builds per-frame or per-token speaker embedding tensor matching OpenUtau convex linear blending. */
function resolveBlendedSpeakerEmbed(
  vb: LoadedVoicebank,
  module: keyof ModuleEmbeddings,
  speakerA: string | null | undefined,
  speakerB: string | null | undefined,
  mixLane: Float32Array | number,
  length: number,
): Float32Array | null {
  const pair = lookupSpeakerPair(vb, module, speakerA, speakerB);
  if (!pair) return null;
  const { a, b } = pair;
  const dim = a.length;
  const out = new Float32Array(length * dim);
  if (!b || b.length !== dim) {
    for (let i = 0; i < length; i++) out.set(a, i * dim);
    return out;
  }
  for (let i = 0; i < length; i++) {
    const rawW = typeof mixLane === "number" ? mixLane : mixLane[Math.min(i, mixLane.length - 1)];
    const w = clamp(rawW, 0, 1);
    const inv = 1 - w;
    const base = i * dim;
    for (let d = 0; d < dim; d++) {
      out[base + d] = a[d] * inv + b[d] * w;
    }
  }
  return out;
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
  const pitchSteps = Math.max(1, Math.min(100, Math.round(constantParam(request.parameters, PARAM.PITCH_STEPS, 10))));
  const varianceSteps = Math.max(
    1,
    Math.min(100, Math.round(constantParam(request.parameters, PARAM.VARIANCE_STEPS, 20))),
  );
  const depthParam = Math.max(0, Math.min(1, constantParam(request.parameters, PARAM.DEPTH, 1.0)));
  const effectiveDepth = Math.min(config.maxDepth, depthParam * config.maxDepth);
  const velocityMean = constantParam(request.parameters, PARAM.VELOCITY, 1.0);
  const speakerMixMean = clamp(constantParam(request.parameters, PARAM.SPEAKER_MIX, 0.0), 0, 1);
  const langIdx = Math.round(constantParam(request.parameters, PARAM.LANGUAGE, 0));
  const forcedLang = LANGUAGE_ENUM[langIdx] ?? "auto";

  // 1. Lazily load any needed language dictionaries and phonemize notes into OpenUtau word/phoneme sequence
  await preparePhraseLanguages(request.notes, forcedLang, vb);
  const seq = buildPhraseSequence(request.notes, request.sample_rate, config.durFrameHz, vb, forcedLang);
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
      const spk = resolveBlendedSpeakerEmbed(
        vb,
        "dur",
        request.state?.speaker,
        request.state?.speaker_b,
        speakerMixMean,
        numTokens,
      );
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
            const sec = v / config.durFrameHz;
            predictedDurSec[tok + k] = isCons ? sec / velScale : sec;
          } else {
            const sec = (v / Math.max(1e-6, rawSum)) * wordSpanSec;
            predictedDurSec[tok + k] = isCons ? sec / velScale : sec;
          }
        }
        tok += div;
      }
    }
  }

  // Resolve per-module timelines (fast-path reuses acoustic timing when module frame rates match).
  const timing = resolveTiming(
    request.notes,
    seq,
    predictedDurSec,
    request.sample_rate,
    config.frameHz,
    request.length,
  );
  const pitchTiming: ResolvedTiming =
    Math.abs(config.pitchFrameHz - config.frameHz) < 1e-4
      ? timing
      : resolveTiming(request.notes, seq, predictedDurSec, request.sample_rate, config.pitchFrameHz, request.length);
  const varTiming: ResolvedTiming =
    Math.abs(config.varianceFrameHz - config.frameHz) < 1e-4
      ? timing
      : Math.abs(config.varianceFrameHz - config.pitchFrameHz) < 1e-4
        ? pitchTiming
        : resolveTiming(request.notes, seq, predictedDurSec, request.sample_rate, config.varianceFrameHz, request.length);

  const T = timing.totalFrames;
  const Tp = pitchTiming.totalFrames;
  const Tv = varTiming.totalFrames;
  const headAc = Number(timing.tokenDurFrames[0] ?? 8n);
  const tailAc = Number(timing.tokenDurFrames[timing.tokenDurFrames.length - 1] ?? 8n);
  const headPitch = Number(pitchTiming.tokenDurFrames[0] ?? 8n);
  const tailPitch = Number(pitchTiming.tokenDurFrames[pitchTiming.tokenDurFrames.length - 1] ?? 8n);
  const headVar = Number(varTiming.tokenDurFrames[0] ?? 8n);
  const tailVar = Number(varTiming.tokenDurFrames[varTiming.tokenDurFrames.length - 1] ?? 8n);
  const acFrameMs = 1000 / config.frameHz;
  const pitchFrameMs = 1000 / config.pitchFrameHz;
  const varFrameMs = 1000 / config.varianceFrameHz;
  tools.progress(0.5);

  // Helper to run ph_dur-based linguistic encoder (pitch / variance) using post-timing active tokens
  const runFrameLinguistic = async (session: OrtTypes.InferenceSession, modTiming: ResolvedTiming) => {
    const nTok = modTiming.tokens.length;
    const nWords = modTiming.wordDiv.length;
    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(session.inputNames);
    if (names.has("tokens")) feeds.tokens = new ort.Tensor("int64", modTiming.varianceTokenIds, [1, nTok]);
    if (names.has("languages")) feeds.languages = new ort.Tensor("int64", modTiming.languageIds, [1, nTok]);
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", modTiming.tokenDurFrames, [1, nTok]);
    if (names.has("word_div")) feeds.word_div = new ort.Tensor("int64", modTiming.wordDiv, [1, nWords]);
    if (names.has("word_dur")) feeds.word_dur = new ort.Tensor("int64", modTiming.wordDurFrames, [1, nWords]);
    const res = await session.run(feeds);
    return res.encoder_out ?? pickOutput(res, ["encoder_out"]);
  };

  // 3. Pitch predictor (OpenUtau PEXP expr + PaddedNoteTimeline + user pitch_curve)
  const { midi: baseMidiPitch, bendSemitones: bendPitch, hasUserBend: hasBendPitch } = buildBasePitchMidi(
    request.notes,
    Tp,
    pitchTiming.originSec,
    config.pitchFrameHz,
    request.sample_rate,
  );
  let f0MidiPitch = baseMidiPitch.slice();

  if (sessions.pitch) {
    checkAborted(tools.signal);
    const pitchEnc = sessions.linguisticPitch ? await runFrameLinguistic(sessions.linguisticPitch, pitchTiming) : durEncoderOut;
    const pitchExprLane = sampleParamFrames(request.parameters, PARAM.PITCH_EXPR, 1.0, Tp, pitchTiming.originSec, config.pitchFrameHz);
    for (let f = 0; f < Tp; f++) pitchExprLane[f] = clamp(pitchExprLane[f], 0, 1);
    const pitchSpeakerMix = sampleParamFrames(request.parameters, PARAM.SPEAKER_MIX, 0.0, Tp, pitchTiming.originSec, config.pitchFrameHz);

    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.pitch.inputNames);
    const numNoteSegs = pitchTiming.noteDurFrames.length;
    if (names.has("encoder_out") && pitchEnc) feeds.encoder_out = pitchEnc;
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", pitchTiming.tokenDurFrames, [1, pitchTiming.tokens.length]);
    if (names.has("note_midi")) feeds.note_midi = new ort.Tensor("float32", pitchTiming.noteMidi, [1, numNoteSegs]);
    if (names.has("note_rest")) feeds.note_rest = new ort.Tensor("bool", pitchTiming.noteRest, [1, numNoteSegs]);
    if (names.has("note_dur")) feeds.note_dur = new ort.Tensor("int64", pitchTiming.noteDurFrames, [1, numNoteSegs]);
    if (names.has("pitch")) feeds.pitch = new ort.Tensor("float32", baseMidiPitch, [1, Tp]);
    if (names.has("expr")) feeds.expr = new ort.Tensor("float32", pitchExprLane, [1, Tp]);
    if (names.has("retake")) feeds.retake = new ort.Tensor("bool", new Uint8Array(Tp).fill(1), [1, Tp]);
    if (names.has("steps")) feeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(pitchSteps)]), []);
    if (names.has("speedup")) {
      feeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(legacySpeedupForSteps(pitchSteps))]), []);
    }
    if (names.has("spk_embed")) {
      const spk = resolveBlendedSpeakerEmbed(
        vb,
        "pitch",
        request.state?.speaker,
        request.state?.speaker_b,
        pitchSpeakerMix,
        Tp,
      );
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, Tp, spk.length / Tp]);
    }
    const res = await sessions.pitch.run(feeds);
    const pred = pickOutput(res, ["pitch_pred", "f0_pred", "pitch"]).data as Float32Array;
    if (pred.length === Tp) {
      let meanAbs = 0;
      for (let f = 0; f < Tp; f++) meanAbs += Math.abs(pred[f]);
      const isDelta = meanAbs / Tp < 20;
      for (let f = 0; f < Tp; f++) {
        const p = Number.isFinite(pred[f]) ? (isDelta ? baseMidiPitch[f] + pred[f] : pred[f]) : baseMidiPitch[f];
        f0MidiPitch[f] = p + (hasBendPitch[f] ? bendPitch[f] : 0);
      }
    }
  }

  // Resample predicted pitch contour onto variance and acoustic frame grids when module hop sizes differ.
  const f0MidiVar = resamplePaddedCurve(f0MidiPitch, Tv, headPitch, tailPitch, headVar, tailVar, pitchFrameMs, varFrameMs);
  const f0Midi = resamplePaddedCurve(f0MidiPitch, T, headPitch, tailPitch, headAc, tailAc, pitchFrameMs, acFrameMs);
  const f0Hz = midiToHz(f0Midi);
  tools.progress(0.62);

  // 4. Variance predictor (OpenUtau toneShift on pitch input + ResamplePaddedCurve + ApplyVarianceDelta clamping)
  const rawGenderLane = sampleParamFrames(request.parameters, PARAM.GENDER, 0.0, T, timing.originSec, config.frameHz);
  const genderLane = new Float32Array(T);
  for (let f = 0; f < T; f++) {
    genderLane[f] = scaleOpenUtauGender(clamp(rawGenderLane[f], -1.0, 1.0), config.keyShiftRange);
  }
  const velocityLane = sampleParamFrames(request.parameters, PARAM.VELOCITY, 1.0, T, timing.originSec, config.frameHz);
  const breathOffset = sampleParamFrames(request.parameters, PARAM.BREATHINESS, 0.0, T, timing.originSec, config.frameHz);
  const tensionOffset = sampleParamFrames(request.parameters, PARAM.TENSION, 0.0, T, timing.originSec, config.frameHz);
  const energyOffset = sampleParamFrames(request.parameters, PARAM.ENERGY, 0.0, T, timing.originSec, config.frameHz);
  const voicingOffset = sampleParamFrames(request.parameters, PARAM.VOICING, 0.0, T, timing.originSec, config.frameHz);
  const toneShiftAc = sampleParamFrames(request.parameters, PARAM.TONE_SHIFT, 0.0, T, timing.originSec, config.frameHz);
  const speakerMixAc = sampleParamFrames(request.parameters, PARAM.SPEAKER_MIX, 0.0, T, timing.originSec, config.frameHz);

  let energy: Float32Array = new Float32Array(T);
  let breathiness: Float32Array = new Float32Array(T);
  let voicing: Float32Array = new Float32Array(T);
  let tension: Float32Array = new Float32Array(T);

  if (sessions.variance) {
    checkAborted(tools.signal);
    const varEnc = sessions.linguisticVariance
      ? await runFrameLinguistic(sessions.linguisticVariance, varTiming)
      : durEncoderOut;
    const toneShiftVar = sampleParamFrames(request.parameters, PARAM.TONE_SHIFT, 0.0, Tv, varTiming.originSec, config.varianceFrameHz);
    const speakerMixVar = sampleParamFrames(request.parameters, PARAM.SPEAKER_MIX, 0.0, Tv, varTiming.originSec, config.varianceFrameHz);
    const shiftedVarPitch = new Float32Array(Tv);
    for (let f = 0; f < Tv; f++) shiftedVarPitch[f] = f0MidiVar[f] + toneShiftVar[f];

    const feeds: Record<string, OrtTypes.Tensor> = {};
    const names = new Set(sessions.variance.inputNames);
    if (names.has("encoder_out") && varEnc) feeds.encoder_out = varEnc;
    if (names.has("ph_dur")) feeds.ph_dur = new ort.Tensor("int64", varTiming.tokenDurFrames, [1, varTiming.tokens.length]);
    if (names.has("pitch")) feeds.pitch = new ort.Tensor("float32", shiftedVarPitch, [1, Tv]);
    if (names.has("energy")) feeds.energy = new ort.Tensor("float32", new Float32Array(Tv), [1, Tv]);
    if (names.has("breathiness")) feeds.breathiness = new ort.Tensor("float32", new Float32Array(Tv), [1, Tv]);
    if (names.has("voicing")) feeds.voicing = new ort.Tensor("float32", new Float32Array(Tv), [1, Tv]);
    if (names.has("tension")) feeds.tension = new ort.Tensor("float32", new Float32Array(Tv), [1, Tv]);
    if (names.has("retake")) {
      const k =
        [names.has("energy"), names.has("breathiness"), names.has("voicing"), names.has("tension")].filter(Boolean).length || 1;
      feeds.retake = new ort.Tensor("bool", new Uint8Array(Tv * k).fill(1), [1, Tv, k]);
    }
    if (names.has("steps")) feeds.steps = new ort.Tensor("int64", BigInt64Array.from([BigInt(varianceSteps)]), []);
    if (names.has("speedup")) {
      feeds.speedup = new ort.Tensor("int64", BigInt64Array.from([BigInt(legacySpeedupForSteps(varianceSteps))]), []);
    }
    if (names.has("spk_embed")) {
      const spk = resolveBlendedSpeakerEmbed(
        vb,
        "variance",
        request.state?.speaker,
        request.state?.speaker_b,
        speakerMixVar,
        Tv,
      );
      if (spk) feeds.spk_embed = new ort.Tensor("float32", spk, [1, Tv, spk.length / Tv]);
    }
    const res = await sessions.variance.run(feeds);
    const toAc = (t: OrtTypes.Tensor | undefined, fallback: Float32Array) =>
      t
        ? resamplePaddedCurve(
            Float32Array.from(t.data as Float32Array),
            T,
            headVar,
            tailVar,
            headAc,
            tailAc,
            varFrameMs,
            acFrameMs,
          )
        : fallback;
    energy = toAc(res.energy_pred, energy);
    breathiness = toAc(res.breathiness_pred, breathiness);
    voicing = toAc(res.voicing_pred, voicing);
    tension = toAc(res.tension_pred, tension);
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
  // OpenUtau DiffSingerRenderer: apply toneShift to acoustic f0 when vocoder.pitch_controllable is true.
  const acousticF0Hz = new Float32Array(T);
  const acousticMidi = new Float32Array(T);
  for (let f = 0; f < T; f++) {
    const shift = config.vocoderPitchControllable ? toneShiftAc[f] : 0;
    acousticMidi[f] = f0Midi[f] + shift;
    acousticF0Hz[f] = shift === 0 ? f0Hz[f] : f0Hz[f] * Math.pow(2, shift / 12);
  }

  checkAborted(tools.signal);
  const numOutTokens = timing.tokens.length;
  const acousticFeeds: Record<string, OrtTypes.Tensor> = {};
  const aNames = new Set(sessions.acoustic.inputNames);
  if (aNames.has("tokens")) acousticFeeds.tokens = new ort.Tensor("int64", timing.tokenIds, [1, numOutTokens]);
  if (aNames.has("languages")) acousticFeeds.languages = new ort.Tensor("int64", timing.languageIds, [1, numOutTokens]);
  if (aNames.has("durations")) acousticFeeds.durations = new ort.Tensor("int64", timing.tokenDurFrames, [1, numOutTokens]);
  if (aNames.has("f0")) acousticFeeds.f0 = new ort.Tensor("float32", acousticF0Hz, [1, T]);
  if (aNames.has("pitch")) acousticFeeds.pitch = new ort.Tensor("float32", acousticMidi, [1, T]);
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
    const spk = resolveBlendedSpeakerEmbed(
      vb,
      "acoustic",
      request.state?.speaker,
      request.state?.speaker_b,
      speakerMixAc,
      T,
    );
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

  // 6. Vocoder (WebGPU) -> PCM waveform (uses unshifted f0Hz matching OpenUtau pitch_controllable)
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
