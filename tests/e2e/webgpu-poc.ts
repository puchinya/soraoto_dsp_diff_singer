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
import { phonemesOf } from "../../../soraoto_dsl/engine/host/phonemes.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const pkgBytes = await readFile(path.join(root, "dist/diff-singer.soraotoplug"));

// Minimal ONNX protobuf encoder (IR v8, opset 17) so we can run REAL ONNX models on WebGPU EP with zero external downloads.
function varint(n: number | bigint): Uint8Array {
  let v = BigInt(n);
  const out: number[] = [];
  do {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v > 0n) b |= 0x80;
    out.push(b);
  } while (v > 0n);
  return Uint8Array.from(out);
}
function pbBytes(field: number, data: Uint8Array): Uint8Array {
  return concat([varint((field << 3) | 2), varint(data.length), data]);
}
function pbStr(field: number, text: string): Uint8Array {
  return pbBytes(field, new TextEncoder().encode(text));
}
function pbInt(field: number, val: number | bigint): Uint8Array {
  return concat([varint((field << 3) | 0), varint(val)]);
}
function pbFloat(field: number, val: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setFloat32(0, val, true);
  return concat([varint((field << 3) | 5), b]);
}
function concat(chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const out = new Uint8Array(total);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}
function valueInfo(name: string, elemType: number, dims: (number | string)[]): Uint8Array {
  const shape = concat(dims.map((d) => pbBytes(1, typeof d === "number" ? pbInt(1, d) : pbStr(2, d))));
  const tensorType = concat([pbInt(1, elemType), pbBytes(2, shape)]);
  return concat([pbStr(1, name), pbBytes(2, pbBytes(1, tensorType))]);
}
function scalarTensor(name: string, val: number): Uint8Array {
  return concat([pbInt(2, 1), pbFloat(4, val), pbStr(8, name)]);
}
function buildUnaryScaleOnnx(inName: string, outName: string, scale: number, dims: (number | string)[]): Uint8Array {
  const node = concat([pbStr(1, inName), pbStr(1, "scale"), pbStr(2, outName), pbStr(4, "Mul")]);
  const graph = concat([
    pbBytes(1, node),
    pbStr(2, "mini"),
    pbBytes(5, scalarTensor("scale", scale)),
    pbBytes(11, valueInfo(inName, 1, dims)),
    pbBytes(12, valueInfo(outName, 1, dims)),
  ]);
  const opset = concat([pbStr(1, ""), pbInt(2, 17)]);
  return concat([pbInt(1, 8), pbBytes(7, graph), pbBytes(8, opset)]);
}

// Acoustic: f0 [1, T] -> mel [1, T] (f0 * 0.001)
// Vocoder: mel [1, T] -> waveform [1, T] (Sin(mel) or Mul(mel, 0.5))
const acousticOnnx = buildUnaryScaleOnnx("f0", "mel", 0.001, [1, "T"]);
const vocoderOnnx = buildUnaryScaleOnnx("mel", "waveform", 0.5, [1, "T"]);

function crc32(bytes: Uint8Array): number {
  let c = ~0;
  for (let i = 0; i < bytes.length; i++) {
    c ^= bytes[i];
    for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0xedb88320 : c >>> 1;
  }
  return ~c >>> 0;
}
function packStoredZip(entries: { path: string; bytes: Uint8Array }[]): Buffer {
  const parts: Uint8Array[] = [];
  const cd: Uint8Array[] = [];
  const u16 = (...v: number[]) => v.flatMap((n) => [n & 255, n >>> 8]);
  const u32 = (...v: number[]) => v.flatMap((n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, n >>> 24]);
  let at = 0;
  for (const e of entries) {
    const name = new TextEncoder().encode(e.path);
    const head = [...u16(20, 0x800, 0, 0, 0x21), ...u32(crc32(e.bytes), e.bytes.length, e.bytes.length), ...u16(name.length, 0)];
    parts.push(Uint8Array.from([...u32(0x04034b50), ...head]), name, e.bytes);
    cd.push(Uint8Array.from([...u32(0x02014b50), ...u16(20), ...head, ...u16(0, 0, 0), ...u32(0, at)]), name);
    at += 30 + name.length + e.bytes.length;
  }
  const cdSize = cd.reduce((n, b) => n + b.length, 0);
  return Buffer.concat([
    ...parts,
    ...cd,
    Uint8Array.from([...u32(0x06054b50), ...u16(0, 0, entries.length, entries.length), ...u32(cdSize, at), ...u16(0)]),
  ]);
}

const voicebankZip = packStoredZip([
  { path: "mini/dsconfig.yaml", bytes: new TextEncoder().encode("sample_rate: 44100\nhop_size: 512\nnum_mel_bins: 128\nacoustic: acoustic.onnx\n") },
  { path: "mini/phonemes.txt", bytes: new TextEncoder().encode("SP\nAP\na\ni\nu\ne\no\ns\n") },
  { path: "mini/acoustic.onnx", bytes: acousticOnnx },
  { path: "mini/dsvocoder/vocoder.onnx", bytes: vocoderOnnx },
]);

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
        ],
        state: { voicebank: "mini.zip", seed: 123 },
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
