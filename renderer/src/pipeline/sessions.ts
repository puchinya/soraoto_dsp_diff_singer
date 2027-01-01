/** The ONNX models of a voicebank on the GPU, and the results that they gave last. */
import type * as OrtTypes from "onnxruntime-web/webgpu";
import { makeNoise, NOISE_INPUT, NOISE_LENGTH, noiseAsInput } from "../onnx-noise.ts";
import { hashSeed } from "../rng.ts";
import type { RenderTools } from "../types.ts";
import type { LoadedVoicebank } from "../voicebank.ts";
import type { WebGpuRuntime } from "../webgpu.ts";

type Tensors = OrtTypes.InferenceSession.OnnxValueMapType;

/** Bytes of model outputs to keep: 5 minutes of singing or so. */
const MOST_KEPT = 64 << 20;

export interface Model {
  readonly inputNames: readonly string[];
  run(feeds: Record<string, OrtTypes.Tensor>): Promise<Tensors>;
}

export interface VoicebankSessions {
  vb: LoadedVoicebank;
  linguisticDur: Model | null;
  linguisticPitch: Model | null;
  linguisticVariance: Model | null;
  duration: Model | null;
  pitch: Model | null;
  variance: Model | null;
  acoustic: Model;
  vocoder: Model;
}

export function checkAborted(signal: AbortSignal) {
  if (signal.aborted) {
    throw signal.reason instanceof Error ? signal.reason : new Error("Render cancelled");
  }
}

/** Outputs of models by their inputs, like OpenUtau's DiffSingerCache, but in memory.
 *  What was not used for the longest time goes first. Nobody may change the outputs. */
export class ResultCache {
  #kept = new Map<string, { outputs: Tensors; size: number }>();
  #bytes = 0;
  #most: number;

  constructor(most = MOST_KEPT) {
    this.#most = most;
  }

  get bytes() {
    return this.#bytes;
  }

  async run(id: string, model: Model, feeds: Record<string, OrtTypes.Tensor>): Promise<Tensors> {
    const key = `${await hashFeeds(feeds)} ${id}`;
    const found = this.#kept.get(key);
    if (found) {
      this.#kept.delete(key);
      this.#kept.set(key, found);
      return found.outputs;
    }
    const outputs = await model.run(feeds);
    const size = Object.values(outputs).reduce((n, t) => n + bytesOf(t).length, 0);
    this.#kept.set(key, { outputs, size });
    this.#bytes += size;
    for (const [k, old] of this.#kept) {
      if (this.#bytes <= this.#most) break;
      this.#kept.delete(k);
      this.#bytes -= old.size;
    }
    return outputs;
  }
}

function bytesOf(tensor: OrtTypes.Tensor): Uint8Array {
  const { buffer, byteOffset, byteLength } = tensor.data as Float32Array;
  return new Uint8Array(buffer, byteOffset, byteLength);
}

/** WebGPU needs a secure context, so `crypto.subtle` is always there. */
async function hashFeeds(feeds: Record<string, OrtTypes.Tensor>): Promise<string> {
  const names = Object.keys(feeds).sort();
  const head = JSON.stringify(names.map((n) => [n, feeds[n].type, feeds[n].dims]));
  const all = await new Blob([head, ...names.map((n) => bytesOf(feeds[n]) as Uint8Array<ArrayBuffer>)]).arrayBuffer();
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", all)), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Keeps every model that was read, also when the request that asked for it is cancelled. */
export class SessionStore {
  #runtime: WebGpuRuntime;
  #vb: LoadedVoicebank;
  #sessions = new Map<string, { session: OrtTypes.InferenceSession; noisy: boolean }>();
  #noises = new Map<string, { seed: number; tensor: OrtTypes.Tensor }>();
  #results = new ResultCache();

  constructor(runtime: WebGpuRuntime, vb: LoadedVoicebank) {
    this.#runtime = runtime;
    this.#vb = vb;
  }

  async #model(id: string, read: () => Promise<Uint8Array>, seed: number, signal: AbortSignal): Promise<Model> {
    let own = this.#sessions.get(id);
    if (!own) {
      checkAborted(signal);
      const bytes = await read();
      checkAborted(signal);
      const { model, left } = noiseAsInput(bytes);
      if (left.length > 0) console.warn(`${id || "The vocoder"} may give another sound each time, because of these ONNX nodes: ${left.join(", ")}`);
      own = { session: await this.#runtime.createSession(model ?? bytes), noisy: model !== null };
      this.#sessions.set(id, own);
    }
    const { session, noisy } = own;
    const { inputNames } = session;
    // The kept results have the seed in their key, so the noise is only made for a model that runs.
    const run: Model["run"] = (feeds) => session.run(noisy ? { ...feeds, [NOISE_INPUT]: this.#noise(id, seed) } : feeds);
    return { inputNames, run: (feeds) => this.#results.run(`${seed} ${id}`, { inputNames, run }, feeds) };
  }

  /** It depends only on the seed and the model, so what an edit does not change keeps its noise. */
  #noise(id: string, seed: number): OrtTypes.Tensor {
    let own = this.#noises.get(id);
    if (own?.seed !== seed) {
      own = { seed, tensor: new this.#runtime.ort.Tensor("float32", makeNoise(hashSeed(id, seed)), [NOISE_LENGTH]) };
      this.#noises.set(id, own);
    }
    return own.tensor;
  }

  /** Reads the models that are not there yet. */
  async load({ signal, progress }: RenderTools, seed: number): Promise<VoicebankSessions> {
    const vb = this.#vb;
    const { config, archive, externalVocoder } = vb;
    const inArchive = (path: string) => this.#model(path, () => archive.readBytes(path), seed, signal);
    const optional = async (path: string | null) => (path ? inArchive(path) : null);

    progress(0.04);
    const linguisticDur = await optional(config.linguisticDurPath);
    const duration = await optional(config.durationPath);
    progress(0.1);
    const linguisticPitch = await optional(config.linguisticPitchPath);
    const pitch = await optional(config.pitchPath);
    progress(0.16);
    const linguisticVariance = await optional(config.linguisticVariancePath);
    const variance = await optional(config.variancePath);
    progress(0.22);
    const acoustic = await inArchive(config.acousticPath);
    progress(0.28);
    // No file of the archive has an empty path.
    const vocoder = externalVocoder
      ? await this.#model("", async () => externalVocoder.bytes, seed, signal)
      : await inArchive(config.vocoderPath!);
    progress(0.32);
    return { vb, linguisticDur, linguisticPitch, linguisticVariance, duration, pitch, variance, acoustic, vocoder };
  }

  async dispose() {
    await this.#runtime.releaseSessions([...this.#sessions.values()].map((own) => own.session));
    this.#sessions.clear();
  }
}
