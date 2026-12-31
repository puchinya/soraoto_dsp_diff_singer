/** §31.16 renderer/main.js entry point for DiffSinger (WebGPU required). */
import { createRenderer } from "./renderer.ts";
import type { RendererHost } from "./types.ts";
import { initWebGpuRuntime } from "./webgpu.ts";

export default async function create(host: RendererHost) {
  // Verify WebGPU and initialize ONNX Runtime Web (WebGPU EP) immediately; no CPU fallback.
  return createRenderer(host, await initWebGpuRuntime(host));
}
