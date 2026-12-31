/** WebGPU verification and ONNX Runtime Web (WebGPU EP) initialization.
 *  Strictly requires WebGPU; never falls back to CPU inference. */
import * as ort from "onnxruntime-web/webgpu";
import type { RendererHost } from "./types.ts";

export const ORT_WASM_PATH = "renderer/ort-wasm-simd-threaded.asyncify.wasm";

export interface WebGpuRuntime {
  ort: typeof ort;
  adapterInfo: string;
  createSession(modelBytes: Uint8Array): Promise<ort.InferenceSession>;
  /** Releases all sessions. ONNX Runtime keeps its device until then, also a lost one, and takes a new one after that. */
  releaseSessions(sessions: ort.InferenceSession[]): Promise<void>;
  /** The device of the sessions was lost. */
  readonly lost: boolean;
  /** The same after an error, which may come shortly before the news that the device was lost. */
  lostAfterError(): Promise<boolean>;
}

interface GpuDeviceLike {
  destroy(): void;
  lost: Promise<unknown>;
}

interface WebGpuAdapterLike {
  info?: { vendor?: string; architecture?: string; description?: string };
  requestDevice(): Promise<GpuDeviceLike>;
}

interface WebGpuLike {
  requestAdapter(options?: { powerPreference?: string }): Promise<WebGpuAdapterLike | null>;
}

/** An ONNX model that returns its only input. */
const SMALLEST_MODEL = Uint8Array.from([
  8, 8, 58, 55, 10, 16, 10, 1, 120, 18, 1, 121, 34, 8, ...new TextEncoder().encode("Identity"), 18, 1, 103,
  90, 15, 10, 1, 120, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 1,
  98, 15, 10, 1, 121, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 1,
  66, 2, 16, 17,
]);

/** Ends the thread with an error. The host then starts a new one, and asks for the phrase again (§31.16). */
function endThread(cause: unknown): Promise<never> {
  setTimeout(() => {
    // The host gets only the text.
    throw new Error(`ONNX Runtime does not work any more: ${cause instanceof Error ? cause.message : cause}`);
  });
  return new Promise(() => {});
}

/** Verifies WebGPU availability in the current Worker/browser context. */
export async function requireWebGpu(): Promise<string> {
  const gpu = (globalThis as { navigator?: { gpu?: WebGpuLike } }).navigator?.gpu;
  if (!gpu) {
    throw new Error("DiffSinger requires WebGPU, which is not available in this browser.");
  }
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("DiffSinger requires WebGPU, but no compatible GPU adapter was found.");
  }
  const device = await adapter.requestDevice();
  const info = adapter.info;
  const label = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ") || "WebGPU";
  device.destroy();
  return label;
}

/** Initializes ONNX Runtime Web with its packaged JSEP/asyncify WASM binary and WebGPU EP. */
export async function initWebGpuRuntime(host: RendererHost): Promise<WebGpuRuntime> {
  const adapterInfo = await requireWebGpu();
  const wasmBytes = await host.read(ORT_WASM_PATH);

  ort.env.wasm.wasmBinary = wasmBytes.buffer.slice(
    wasmBytes.byteOffset,
    wasmBytes.byteOffset + wasmBytes.byteLength,
  );
  // Compute runs on WebGPU; single-threaded WASM glue avoids sub-worker spawning inside Blob Workers.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;

  let first: ort.InferenceSession | null = null;
  let loss: Promise<void> = new Promise(() => {});
  let lost = false;

  const create = (bytes: Uint8Array) =>
    ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });

  /** Makes a session of a model that cannot fail by itself. If it fails, ONNX Runtime is broken: after it got no device,
   *  or stopped in the middle of making a session, each later session fails, or blocks the thread. */
  const probe = () => create(SMALLEST_MODEL);

  /** Takes a device. */
  const start = async () => {
    await requireWebGpu();
    try {
      first = await probe();
    } catch (e) {
      return endThread(e);
    }
    const own = first;
    const device = (await ort.env.webgpu.device) as unknown as GpuDeviceLike;
    loss = device.lost.then(() => {
      if (first === own) lost = true;
    });
  };

  return {
    ort,
    adapterInfo,
    get lost() {
      return lost;
    },
    async lostAfterError() {
      await Promise.race([loss, new Promise((resolve) => setTimeout(resolve, 100))]);
      return lost;
    },
    async createSession(modelBytes: Uint8Array) {
      if (!first) await start();
      try {
        return await create(modelBytes);
      } catch (e) {
        const session = await probe().catch(() => endThread(e));
        await session.release();
        throw e;
      }
    },
    async releaseSessions(sessions: ort.InferenceSession[]) {
      const all = first ? [first, ...sessions] : sessions;
      first = null;
      lost = false;
      await Promise.allSettled(all.map((s) => s.release()));
    },
  };
}
