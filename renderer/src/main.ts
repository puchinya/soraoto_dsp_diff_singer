/** §31.16 renderer/main.js entry point for DiffSinger (WebGPU required). */
import { createVoicebankSessions, synthesizePhrase, type VoicebankSessions } from "./pipeline/synth.ts";
import type { Rendered, RendererHost, RenderRequest, RenderTools } from "./types.ts";
import { loadVoicebank } from "./voicebank.ts";
import { initWebGpuRuntime } from "./webgpu.ts";

export default async function create(host: RendererHost) {
  // Verify WebGPU and initialize ONNX Runtime Web (WebGPU EP) immediately; no CPU fallback.
  const runtime = await initWebGpuRuntime(host);
  let cached: VoicebankSessions | null = null;

  return {
    async render(request: RenderRequest, tools: RenderTools): Promise<Rendered> {
      const voicebankName = request.state?.voicebank;
      if (!voicebankName) {
        throw new Error("No DiffSinger voicebank is selected. Add a .zip or .ouvb voicebank and select it.");
      }
      const vocoderName = request.state?.vocoder ?? null;
      const cacheKey = `${voicebankName}\0${vocoderName ?? ""}`;

      if (!cached || cached.key !== cacheKey) {
        if (cached) {
          await cached.dispose();
          cached = null;
        }
        const vbBlob = await host.file("voicebanks", voicebankName);
        const vocBlob = vocoderName ? await host.file("vocoders", vocoderName) : null;
        const vb = await loadVoicebank(vbBlob, vocBlob);
        cached = await createVoicebankSessions(runtime, cacheKey, vb, tools);
      }

      return synthesizePhrase(runtime, cached, request, tools);
    },
  };
}
