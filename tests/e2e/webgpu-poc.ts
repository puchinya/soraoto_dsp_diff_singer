/** Phase 0 & E2E WebGPU browser verification for dist/diff-singer.soraotoplug:
 *  - Serves diff-singer.soraotoplug under COOP/COEP headers
 *  - Blocks all external network requests
 *  - Loads renderer/main.js inside a Blob URL Dedicated ES Module Worker (matching soraoto_dsl renderer.worker.ts)
 *  - Synthesizes a phrase with real minimal ONNX acoustic + vocoder models on WebGPU EP
 *  - Verifies that a lost GPU device fails only the phrase that is made, and that a cancelled phrase leaves a working renderer
 *  - Verifies explicit error when WebGPU is unavailable (no CPU fallback). */
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../../renderer/node_modules/@playwright/test/index.mjs";
import { voicebankZip } from "./mini-voicebank.ts";
import { phonemesOf } from "../../../soraoto_dsl/engine/host/phonemes.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const pkgBytes = await readFile(path.join(root, "dist/diff-singer.soraotoplug"));

const html = `<!doctype html><html><body><script type="module">
async function unzip(blob) {
  const bytes = async (a, b) => new DataView(await blob.slice(a, b).arrayBuffer());
  const tail = await bytes(Math.max(0, blob.size - 65557), blob.size);
  let end = tail.byteLength - 22;
  while (end >= 0 && tail.getUint32(end, true) !== 0x06054b50) end--;
  const count = tail.getUint16(end + 10, true), size = tail.getUint32(end + 12, true), from = tail.getUint32(end + 16, true);
  const list = await bytes(from, from + size), out = new Map();
  for (let i = 0, at = 0; i < count; i++) {
    const method = list.getUint16(at + 10, true), packed = list.getUint32(at + 20, true), rawLen = list.getUint32(at + 24, true);
    const nLen = list.getUint16(at + 28, true), eLen = list.getUint16(at + 30, true), cLen = list.getUint16(at + 32, true), head = list.getUint32(at + 42, true);
    const path = new TextDecoder().decode(new Uint8Array(list.buffer, at + 46, nLen));
    at += 46 + nLen + eLen + cLen;
    const lh = await bytes(head, head + 30);
    const start = head + 30 + lh.getUint16(26, true) + lh.getUint16(28, true);
    let body = blob.slice(start, start + packed);
    if (method === 8) body = await new Response(body.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
    if (body.size !== rawLen) throw new Error("unzip mismatch for " + path);
    out.set(path, body);
  }
  return out;
}

window.runRendererTest = async ({ disableWebGpu = false } = {}) => {
  const pkg = await (await fetch("/diff-singer.soraotoplug")).blob();
  const vb = await (await fetch("/mini.zip")).blob();
  const files = await unzip(pkg);
  const workerSrc = \`
    self.onmessage = async ({ data }) => {
      try {
        if (data.disableWebGpu) {
          Object.defineProperty(navigator, "gpu", { value: undefined, configurable: true });
        }
        const url = URL.createObjectURL(new Blob([data.mainJs], { type: "text/javascript" }));
        const { default: create } = await import(url);
        const host = {
          async read(path) {
            const b = data.files.get(path);
            if (!b) throw new Error("missing " + path);
            return new Uint8Array(await b.arrayBuffer());
          },
          async file(slot, name) {
            if (slot === "voicebanks" && name === "mini.zip") return data.vb;
            throw new Error("missing file " + slot + "/" + name);
          },
        };
        const devices = [];
        const { requestDevice } = globalThis.GPUAdapter?.prototype ?? {};
        if (requestDevice) GPUAdapter.prototype.requestDevice = async function (...args) {
          const device = await requestDevice.apply(this, args);
          devices.push(device);
          return device;
        };
        const t0 = performance.now();
        const renderer = await create(host);
        const initMs = performance.now() - t0;
        const progressValues = [];
        const t1 = performance.now();
        const result = await renderer.render(data.request, {
          signal: new AbortController().signal,
          progress: (v) => progressValues.push(v),
        });
        const renderMs = performance.now() - t1;
        const ch0 = result.audio[0];

        // Another pitch, as the kept results answer a request that was there before.
        const again = async (step, at, act) => {
          const stop = new AbortController();
          let acted = false;
          const notes = data.request.notes.map((n) => ({ ...n, pitch: 60 + step }));
          try {
            const r = await renderer.render({ ...data.request, notes }, {
              signal: stop.signal,
              progress: (v) => { if (!acted && v >= at) { acted = true; act?.(stop); } },
            });
            return r.audio[0].reduce((m, x) => Math.max(m, Math.abs(x)), 0);
          } catch (e) {
            return String(e?.message ?? e);
          }
        };
        const lose = () => devices.at(-1).destroy();
        const recovery = {
          during: await again(1, 0.5, lose),
          after: await again(1, 0),
          between: (lose(), await new Promise((r) => setTimeout(r, 50)), await again(2, 0)),
          whileReading: (lose(), await new Promise((r) => setTimeout(r, 50)), await again(3, 0.28, (stop) => stop.abort(new Error("cancelled")))),
          afterCancel: await again(3, 0),
        };
        let peak = 0, finite = true;
        for (let i = 0; i < ch0.length; i++) {
          if (!Number.isFinite(ch0[i])) finite = false;
          peak = Math.max(peak, Math.abs(ch0[i]));
        }
        self.postMessage({ ok: true, initMs, renderMs, length: ch0.length, lead: result.lead, peak, finite, phonemes: result.phonemes, progressCount: progressValues.length, recovery });
      } catch (e) {
        self.postMessage({ ok: false, error: String(e?.message ?? e) });
      }
    };
  \`;
  const worker = new Worker(URL.createObjectURL(new Blob([workerSrc], { type: "text/javascript" })), { type: "module" });
  return await new Promise((resolve) => {
    worker.onmessage = (e) => { worker.terminate(); resolve(e.data); };
    worker.onerror = (e) => { worker.terminate(); resolve({ ok: false, error: e.message || "worker error" }); };
    worker.postMessage({
      disableWebGpu,
      mainJs: files.get("renderer/main.js"),
      files,
      vb,
      request: {
        sample_rate: 48000,
        length: 24000,
        notes: [{
          start: 0,
          end: 24000,
          pitch: 69,
          velocity: 0.9,
          lyric: { surface: "さ", reading: "さ", language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: true, phrase_end: true },
          phonemes: [{ index: 0, offset: -960 }],
          curves: [],
        }],
        parameters: [
          { id: 2, control_hz: 100, values: [0] },
          { id: 3, control_hz: 100, values: [1] },
          { id: 8, control_hz: 100, values: [10] },
          { id: 16, control_hz: 100, values: [123] },
        ],
        state: { voicebank: "mini.zip" },
      },
    });
  });
};
</script></body></html>`;

const server = createServer((req, res) => {
  const headers = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
  };
  if (req.url === "/") {
    res.writeHead(200, { ...headers, "Content-Type": "text/html; charset=utf-8" }).end(html);
  } else if (req.url === "/diff-singer.soraotoplug") {
    res.writeHead(200, { ...headers, "Content-Type": "application/zip" }).end(pkgBytes);
  } else if (req.url === "/mini.zip") {
    res.writeHead(200, { ...headers, "Content-Type": "application/zip" }).end(voicebankZip);
  } else {
    res.writeHead(404).end();
  }
});

await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = (server.address() as { port: number }).port;
const origin = `http://127.0.0.1:${port}`;

const browser = await chromium.launch({
  headless: true,
  args: ["--enable-unsafe-webgpu"],
});

try {
  const page = await browser.newPage();
  let blockedExternal = 0;
  await page.route("**/*", (route: { request(): { url(): string }; continue(): Promise<void>; abort(): Promise<void> }) => {
    const url = route.request().url();
    if (url.startsWith(origin) || url.startsWith("blob:") || url.startsWith("data:")) {
      return route.continue();
    }
    blockedExternal++;
    return route.abort();
  });

  await page.goto(`${origin}/`);

  // 1. WebGPU inference inside Blob URL Dedicated Worker
  const gpuRes = await page.evaluate(() => (globalThis as any).runRendererTest({ disableWebGpu: false }));
  console.log("WebGPU Blob Worker result:", JSON.stringify(gpuRes));
  if (!gpuRes.ok) throw new Error(`WebGPU test failed: ${gpuRes.error}`);
  if (!gpuRes.finite || gpuRes.length <= 0 || gpuRes.peak <= 0) {
    throw new Error(`Invalid audio output: ${JSON.stringify(gpuRes)}`);
  }
  if (!Array.isArray(gpuRes.phonemes) || gpuRes.phonemes.length !== 2) {
    throw new Error(`Expected 2 phonemes for さ, got ${JSON.stringify(gpuRes.phonemes)}`);
  }
  if (gpuRes.phonemes[0].start >= gpuRes.phonemes[0].base_start) {
    throw new Error(`Expected negative offset to shift consonant earlier: ${JSON.stringify(gpuRes.phonemes[0])}`);
  }
  // Verify against soraoto_dsl's normative phonemesOf validator
  const validated = phonemesOf(gpuRes.phonemes, 1, 24000 + 30 * 48000, gpuRes.lead);
  if (validated.length !== 2) throw new Error("phonemesOf validation failed");
  if (blockedExternal !== 0) {
    throw new Error(`Renderer attempted ${blockedExternal} external network request(s)`);
  }

  const { during, after, between, whileReading, afterCancel } = gpuRes.recovery;
  if (!/GPU device was lost/.test(during) || whileReading !== "cancelled" || ![after, between, afterCancel].every((peak) => peak > 0)) {
    throw new Error(`The renderer did not recover: ${JSON.stringify(gpuRes.recovery)}`);
  }

  // 2. Explicit error when WebGPU is unavailable (no CPU fallback)
  const noGpuRes = await page.evaluate(() => (globalThis as any).runRendererTest({ disableWebGpu: true }));
  console.log("No-WebGPU guard result:", JSON.stringify(noGpuRes));
  if (noGpuRes.ok || !/WebGPU/i.test(noGpuRes.error)) {
    throw new Error(`Expected explicit WebGPU error when unavailable, got: ${JSON.stringify(noGpuRes)}`);
  }

  console.log("ALL WEBGPU E2E CHECKS PASSED!");
} finally {
  await browser.close();
  server.close();
}
