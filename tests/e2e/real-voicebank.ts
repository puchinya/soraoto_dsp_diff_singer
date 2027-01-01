/** Real OpenUtau DiffSinger voicebank (CHiAKi + OpenVPI PC-NSF-HiFiGAN) Chromium WebGPU E2E test & benchmark.
 *  Writes synthesized WAV to build/models/chiaki-test.wav (gitignored) and measures cold/warm RTF. */
import { createServer } from "node:http";
import { createReadStream, existsSync, statSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../../renderer/node_modules/@playwright/test/index.mjs";
import { phonemesOf } from "../../../soraoto_dsl/engine/host/phonemes.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const modelsDir = path.join(root, "build/models");
const pkgPath = path.join(root, "dist/diff-singer.soraotoplug");
const vbPath = process.env.VOICEBANK_PATH ?? path.join(modelsDir, "Chiaki.zip");
const vocPath =
  process.env.VOCODER_PATH ??
  path.join(modelsDir, "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep");

if (!existsSync(vbPath)) {
  console.error(`Voicebank not found: ${vbPath}`);
  process.exit(1);
}

const pkgBytes = await readFile(pkgPath);
const hasVocoder = existsSync(vocPath);

function encodeWavMono16(samples: Float32Array, sampleRate: number): Buffer {
  const buf = Buffer.alloc(44 + samples.length * 2);
  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + samples.length * 2, 4);
  buf.write("WAVE", 8);
  buf.write("fmt ", 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(samples.length * 2, 40);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  return buf;
}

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

window.runRealVoicebank = async ({ hasVocoder }) => {
  const pkg = await (await fetch("/diff-singer.soraotoplug")).blob();
  const vb = await (await fetch("/voicebank.zip")).blob();
  const voc = hasVocoder ? await (await fetch("/vocoder.oudep")).blob() : null;
  const files = await unzip(pkg);

  const workerSrc = \`
    self.onmessage = async ({ data }) => {
      try {
        const url = URL.createObjectURL(new Blob([data.mainJs], { type: "text/javascript" }));
        const { default: create } = await import(url);
        const host = {
          async read(path) {
            const b = data.files.get(path);
            if (!b) throw new Error("missing " + path);
            return new Uint8Array(await b.arrayBuffer());
          },
          async file(slot, name) {
            if (slot === "voicebanks") return data.vb;
            if (slot === "vocoders" && data.voc) return data.voc;
            throw new Error("missing file " + slot + "/" + name);
          },
        };
        const gpuInfo = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }).then((a) => a?.info ?? null);
        console.log("[worker] adapter:", JSON.stringify(gpuInfo));
        const t0 = performance.now();
        const renderer = await create(host);
        const initMs = performance.now() - t0;
        console.log("[worker] initMs:", Math.round(initMs));

        // 1. Cold render (loads ONNX models onto WebGPU + compiles shaders + synthesizes)
        const t1 = performance.now();
        const r1 = await renderer.render(data.req1, {
          signal: new AbortController().signal,
          progress: (p) => console.log("[worker] cold progress:", p.toFixed(2), "at", Math.round(performance.now() - t1), "ms"),
        });
        const coldMs = performance.now() - t1;

        // 2. Warm render (sessions cached in VRAM)
        // A pause before each measurement, as the GPU gets slower under load that does not stop.
        const pause = () => new Promise((r) => setTimeout(r, 3000));
        await pause();
        const t2 = performance.now();
        const r2 = await renderer.render(data.req2, {
          signal: new AbortController().signal,
          progress: (p) => console.log("[worker] warm progress:", p.toFixed(2), "at", Math.round(performance.now() - t2), "ms"),
        });
        const warmMs = performance.now() - t2;

        // 3. The same phrase with more breath: the models before the acoustic model have nothing new to do
        await pause();
        const t3 = performance.now();
        await renderer.render({ ...data.req2, parameters: [...data.req2.parameters, { id: 4, control_hz: 100, values: [0.5] }] }, {
          signal: new AbortController().signal,
          progress: (p) => console.log("[worker] edit progress:", p.toFixed(2), "at", Math.round(performance.now() - t3), "ms"),
        });
        const editMs = performance.now() - t3;

        // 4. The same request gives the same sound (§31.16), also in a renderer that keeps no results and has made
        // another phrase before. Another seed gives another sound.
        const tools = { signal: new AbortController().signal, progress: () => {} };
        const fresh = await create(host);
        await fresh.render(data.req2, tools);
        const again = await fresh.render(data.req1, tools);
        const other = await fresh.render({ ...data.req1, parameters: data.req1.parameters.map((p) => (p.id === 16 ? { ...p, values: [43] } : p)) }, tools);
        const isFirst = (r) => r.audio[0].length === r1.audio[0].length && r.audio[0].every((x, i) => x === r1.audio[0][i]);
        const same = isFirst(again);
        const seeded = !isFirst(other);

        const stats = (arr) => {
          let peak = 0, sq = 0, finite = true;
          for (let i = 0; i < arr.length; i++) {
            const v = arr[i];
            if (!Number.isFinite(v)) finite = false;
            const a = Math.abs(v);
            if (a > peak) peak = a;
            sq += v * v;
          }
          return { length: arr.length, peak, rms: Math.sqrt(sq / Math.max(1, arr.length)), finite };
        };

        self.postMessage({
          ok: true,
          initMs,
          coldMs,
          warmMs,
          editMs,
          same,
          seeded,
          cold: { ...stats(r1.audio[0]), lead: r1.lead, phonemes: r1.phonemes },
          warm: { ...stats(r2.audio[0]), lead: r2.lead, phonemes: r2.phonemes },
          pcm: Array.from(r1.audio[0]),
        });
      } catch (e) {
        self.postMessage({ ok: false, error: String(e?.stack ?? e?.message ?? e) });
      }
    };
  \`;

  const makeNotes = (syllables, pitches, sr) => {
    const step = Math.round(0.375 * sr); // 160 BPM quarter-ish notes (~3.0s for 8 notes)
    return syllables.map((s, i) => ({
      start: i * step,
      end: (i + 1) * step,
      pitch: pitches[i],
      velocity: 0.85,
      lyric: {
        surface: s,
        reading: s,
        language: "ja-JP",
        index: 0,
        count: 1,
        word_after: true,
        phrase_start: i === 0,
        phrase_end: i === syllables.length - 1,
      },
      phonemes: i === 0 ? [{ index: 0, offset: -960 }] : [],
      curves: i === 3 ? [{ expression: 1, points: [[i * step, 0], [i * step + step / 2, 0.5], [(i + 1) * step, 0]] }] : [],
    }));
  };

  const sr = 48000;
  const notes1 = makeNotes(["さ", "く", "ら", "の", "は", "な", "が", "さ"], [64, 67, 69, 67, 71, 69, 67, 64], sr);
  const notes2 = makeNotes(["そ", "ら", "の", "う", "た", "を", "う", "た"], [67, 69, 71, 72, 71, 69, 67, 64], sr);
  const state = { voicebank: "Chiaki.zip", ...(hasVocoder && { vocoder: "pc_nsf_hifigan.oudep" }) };
  const params = [
    { id: 2, control_hz: 100, values: [0] },
    { id: 3, control_hz: 100, values: [1] },
    { id: 8, control_hz: 100, values: [20] },
    { id: 9, control_hz: 100, values: [1] },
    { id: 16, control_hz: 100, values: [42] },
  ];

  const worker = new Worker(URL.createObjectURL(new Blob([workerSrc], { type: "text/javascript" })), { type: "module" });
  return await new Promise((resolve) => {
    worker.onmessage = (e) => { worker.terminate(); resolve(e.data); };
    worker.onerror = (e) => { worker.terminate(); resolve({ ok: false, error: e.message || "worker error" }); };
    worker.postMessage({
      mainJs: files.get("renderer/main.js"),
      files,
      vb,
      voc,
      req1: { sample_rate: sr, length: notes1.at(-1).end, notes: notes1, parameters: params, state },
      req2: { sample_rate: sr, length: notes2.at(-1).end, notes: notes2, parameters: params, state },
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
  } else if (req.url === "/voicebank.zip") {
    res.writeHead(200, { ...headers, "Content-Type": "application/zip", "Content-Length": statSync(vbPath).size });
    createReadStream(vbPath).pipe(res);
  } else if (req.url === "/vocoder.oudep" && hasVocoder) {
    res.writeHead(200, { ...headers, "Content-Type": "application/zip", "Content-Length": statSync(vocPath).size });
    createReadStream(vocPath).pipe(res);
  } else {
    res.writeHead(404).end();
  }
});

await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = (server.address() as { port: number }).port;
const origin = `http://127.0.0.1:${port}`;

const browser = await chromium.launch({
  headless: true,
  args: ["--enable-unsafe-webgpu", "--use-gl=angle", "--use-angle=metal"],
});

try {
  const page = await browser.newPage();
  page.on("console", (msg) => {
    const t = msg.text();
    if (t.startsWith("[worker]") || msg.type() === "error") {
      console.log(`[browser ${msg.type()}]`, t);
    }
  });
  await page.goto(`${origin}/`);
  const res = await page.evaluate((opts: { hasVocoder: boolean }) => (globalThis as any).runRealVoicebank(opts), {
    hasVocoder,
  });

  if (!res.ok) {
    throw new Error(`Real voicebank synthesis failed:\n${res.error}`);
  }

  const audioSec1 = res.cold.length / 48000;
  const audioSec2 = res.warm.length / 48000;
  console.log(
    JSON.stringify(
      {
        initMs: Math.round(res.initMs),
        coldMs: Math.round(res.coldMs),
        warmMs: Math.round(res.warmMs),
        editMs: Math.round(res.editMs),
        coldAudioSec: Number(audioSec1.toFixed(2)),
        warmAudioSec: Number(audioSec2.toFixed(2)),
        warmRtf: Number((res.warmMs / 1000 / audioSec2).toFixed(3)),
        coldStats: { peak: Number(res.cold.peak.toFixed(4)), rms: Number(res.cold.rms.toFixed(4)), lead: res.cold.lead, phonemes: res.cold.phonemes.length },
        warmStats: { peak: Number(res.warm.peak.toFixed(4)), rms: Number(res.warm.rms.toFixed(4)), lead: res.warm.lead, phonemes: res.warm.phonemes.length },
      },
      null,
      2,
    ),
  );

  // Validate returned phonemes against soraoto_dsl phonemesOf
  phonemesOf(res.cold.phonemes, 8, Math.round(3.0 * 48000) + 30 * 48000, res.cold.lead);
  phonemesOf(res.warm.phonemes, 8, Math.round(3.0 * 48000) + 30 * 48000, res.warm.lead);

  if (!res.same) throw new Error("The same request gave another sound");
  if (!res.seeded) throw new Error("Another seed gave the same sound");
  if (!res.cold.finite || !res.warm.finite) throw new Error("Non-finite audio sample produced");
  if (res.cold.rms < 0.005 || res.warm.rms < 0.005) throw new Error("Audio output is nearly silent");

  const wavPath = path.join(modelsDir, "chiaki-test.wav");
  await writeFile(wavPath, encodeWavMono16(Float32Array.from(res.pcm), 48000));
  console.log(`Wrote synthesized WAV to ${wavPath}`);
} finally {
  await browser.close();
  server.close();
}
