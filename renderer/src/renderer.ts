/** Renders one phrase after the other, and keeps the models of the last voicebank (§31.16). */
import { constantParam } from "./pipeline/curves.ts";
import { SessionStore } from "./pipeline/sessions.ts";
import { synthesizePhrase } from "./pipeline/synth.ts";
import { PARAM, type Rendered, type RendererHost, type RenderRequest, type RenderTools } from "./types.ts";
import { loadVoicebank } from "./voicebank.ts";
import type { WebGpuRuntime } from "./webgpu.ts";

export function createRenderer(host: RendererHost, runtime: WebGpuRuntime) {
  let cached: { key: string; store: SessionStore } | null = null;

  return {
    async render(request: RenderRequest, tools: RenderTools): Promise<Rendered> {
      const voicebankName = request.state?.voicebank;
      if (!voicebankName) {
        // Everybody who begins meets this one, and the Host does not tell a renderer its language.
        throw new Error("音源が選ばれていません。DiffSinger の画面で、音源を追加するか「音源を選ぶ」を押してください。 / No DiffSinger voicebank is selected. Add or choose one on the screen of DiffSinger.");
      }
      const vocoderName = request.state?.vocoder ?? null;
      const key = `${voicebankName}\0${vocoderName ?? ""}`;

      // The models on a lost device do not work any more.
      if (cached && (cached.key !== key || runtime.lost)) {
        const { store } = cached;
        cached = null;
        await store.dispose();
      }
      if (!cached) {
        const vbBlob = await host.file("voicebanks", voicebankName);
        const vocBlob = vocoderName ? await host.file("vocoders", vocoderName) : null;
        cached = { key, store: new SessionStore(runtime, await loadVoicebank(vbBlob, vocBlob)) };
      }

      const failed = (cause?: unknown) =>
        new Error("The GPU device was lost while the phrase was made. The next phrase starts the GPU again.", { cause });
      let rendered: Rendered;
      try {
        rendered = await synthesizePhrase(runtime, await cached.store.load(tools, constantParam(request.parameters, PARAM.SEED, 0)), request, tools);
      } catch (e) {
        throw !tools.signal.aborted && (await runtime.lostAfterError()) ? failed(e) : e;
      }
      if (runtime.lost) throw failed();
      return rendered;
    },
  };
}
