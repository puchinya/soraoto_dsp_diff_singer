/** Renders a score with this renderer's code on Chromium's WebGPU, and keeps what goes into and out of each model.
 *  Arguments: <voicebank.zip> <score.json> <output prefix> [seed ...] */
import { createReadStream, statSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";
import { chromium } from "../../renderer/node_modules/@playwright/test/index.mjs";
import { build } from "../../renderer/node_modules/esbuild/lib/main.js";

const R = path.resolve(import.meta.dirname, "../..");
const [zip, scorePath, output, ...seeds] = process.argv.slice(2);
const score = JSON.parse(await readFile(scorePath, "utf8"));

const code = `
import { createRenderer } from ${JSON.stringify(R + "/renderer/src/renderer.ts")};
import { initWebGpuRuntime } from ${JSON.stringify(R + "/renderer/src/webgpu.ts")};
self.onmessage = async ({ data }) => {
  try {
    const wasm = new Uint8Array(await (await fetch("/ort.wasm")).arrayBuffer());
    const zip = await (await fetch("/voicebank.zip")).blob();
    const host = { read: async () => wasm, file: async () => zip };
    const runtime = await initWebGpuRuntime(host);
    const trace = {};
    const plain = (t) => ({ dims: t.dims, data: Array.from(t.data, Number) });
    const create = runtime.createSession.bind(runtime);
    const wrapped = new Proxy(runtime, { get: (r, k) => k === "createSession" ? async (bytes) => {
      const session = await create(bytes);
      return new Proxy(session, { get: (s, n) => {
        if (n === "run") return async (feeds) => {
          const out = await s.run(feeds);
          const id = [s.inputNames, s.outputNames].join(">");
          const keep = (o) => Object.fromEntries(Object.entries(o).filter(([k]) => !/encoder_out|spk_embed|x_masks|noise|waveform/.test(k)).map(([k, t]) => [k, plain(t)]));
          trace[id] = { in: keep(feeds), out: keep(out) };
          return out;
        };
        const v = Reflect.get(s, n, s); return typeof v === "function" ? v.bind(s) : v;
      } });
    } : k === "releaseSessions" ? r.releaseSessions : Reflect.get(r, k, r) });
    const renderer = createRenderer(host, wrapped);
    const all = [];
    for (const seed of data.seeds) {
      const r = await renderer.render({ ...data.request, parameters: [...data.request.parameters, { id: 16, control_hz: 100, values: [seed] }], state: { voicebank: "v.zip" } }, { signal: new AbortController().signal, progress() {} });
      all.push({ seed, lead: r.lead, phonemes: r.phonemes, audio: Array.from(r.audio[0]), trace: structuredClone(trace) });
    }
    postMessage({ all });
  } catch (e) { postMessage({ error: String(e?.stack ?? e) }); }
};`;
const js = (await build({ stdin: { contents: code, resolveDir: R + "/renderer/src", loader: "ts" }, bundle: true, format: "esm", write: false })).outputFiles[0].text;

const sampleRate = 44100;
const first = score.notes[0].position;
const at = (tick: number) => Math.round(((tick - first) / 480) * (60 / score.bpm) * sampleRate);
/** The curves of OpenUtau as parameters of this plugin (docs/specs/diff-singer-spec.md). */
const PARAMETERS: Record<string, [number, (v: number) => number]> = {
  genc: [2, (v) => v / 100], velc: [3, (v) => 2 ** ((v - 100) / 100)], brec: [4, (v) => v / 100], tenc: [5, (v) => v / 100], shfc: [14, (v) => v / 100],
};
const parameters = Object.entries((score.curves ?? {}) as Record<string, number>).map(([name, v]) => ({ id: PARAMETERS[name][0], control_hz: 100, values: [PARAMETERS[name][1](v)] }));
const notes = score.notes.map((n: any, i: number) => ({
  start: at(n.position), end: at(n.position + n.duration), pitch: n.tone, velocity: 0.65, phonemes: [], curves: [],
  lyric: { surface: n.lyric, reading: n.lyric, language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: i === 0, phrase_end: i === score.notes.length - 1 },
}));
const request = { sample_rate: sampleRate, length: notes.at(-1).end, notes, parameters };

const server = createServer((req, res) => {
  const send = (type: string, body: string) => res.writeHead(200, { "Content-Type": type }).end(body);
  if (req.url === "/") send("text/html", "<!doctype html>");
  else if (req.url === "/worker.js") send("text/javascript", js);
  else {
    const file = req.url === "/ort.wasm" ? R + "/renderer/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm" : zip;
    res.writeHead(200, { "Content-Length": statSync(file).size });
    createReadStream(file).pipe(res);
  }
});
await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
const browser = await chromium.launch({ headless: true, args: ["--enable-unsafe-webgpu", "--use-gl=angle", "--use-angle=metal"] });
try {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${(server.address() as any).port}/`);
  const result: any = await page.evaluate((data: any) => new Promise((resolve) => {
    const w = new Worker("/worker.js", { type: "module" });
    w.onmessage = (e) => resolve(e.data);
    w.onerror = (e) => resolve({ error: e.message });
    w.postMessage(data);
  }), { request, seeds: (seeds.length ? seeds : ["0"]).map(Number) });
  if (result.error) throw new Error(result.error);
  for (const { seed, lead, phonemes, audio, trace } of result.all) {
    await writeFile(`${output}.${seed}.f32`, Buffer.from(Float32Array.from(audio).buffer));
    const originMs = (first / 480) * (60000 / score.bpm);
    await writeFile(`${output}.${seed}.json`, JSON.stringify({ sampleRate, startMs: originMs - (lead / sampleRate) * 1000, originMs, phonemes, trace }));
    console.log(output, "seed", seed, "samples", audio.length, "lead", lead);
  }
} finally {
  await browser.close();
  server.close();
}
