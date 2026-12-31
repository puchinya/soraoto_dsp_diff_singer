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

  let device: GpuDeviceLike | null = null;
  let lost = false;

  return {
    ort,
    adapterInfo,
    get lost() {
      return lost;
    },
    async createSession(modelBytes: Uint8Array) {
      // ONNX Runtime never answers if it gets no adapter for a new device.
      if (!device) await requireWebGpu();
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      if (!device) {
        const own = (device = (await ort.env.webgpu.device) as unknown as GpuDeviceLike);
        void own.lost.then(() => {
          if (device === own) lost = true;
        });
      }
      return session;
    },
    async releaseSessions(sessions: ort.InferenceSession[]) {
      device = null;
      lost = false;
      await Promise.allSettled(sessions.map((s) => s.release()));
    },
  };
}
