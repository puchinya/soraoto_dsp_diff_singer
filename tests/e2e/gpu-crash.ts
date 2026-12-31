/** Kills the GPU process of the browser while models are read, and while one runs, and lets a buffer fail while models are read. The host's own renderer code (soraoto_dsl)
 *  runs dist/diff-singer.soraotoplug here, as it has to start a new thread when ONNX Runtime does not work any more. */
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../../renderer/node_modules/@playwright/test/index.mjs";
import { build } from "../../renderer/node_modules/esbuild/lib/main.js";
import { voicebankZip } from "./mini-voicebank.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const host = path.join(root, "../soraoto_dsl/engine/host");
const bundled = async (entry: string) =>
  (await build({ entryPoints: [entry], bundle: true, format: "esm", platform: "browser", target: "es2023", external: ["node:*"], write: false })).outputFiles[0].text;
const [hostJs, workerJs, pkg] = await Promise.all([
  bundled(path.join(host, "renderer.ts")),
  bundled(path.join(host, "renderer.worker.ts")),
  readFile(path.join(root, "dist/diff-singer.soraotoplug")),
]);

// The first use of the GPU after `/arm` waits until the server has killed the GPU process, so it dies in the middle of the work.
// Without a kill, that use fails as if there were no memory left.
const hook = `
  const { createBuffer } = GPUDevice.prototype;
  GPUDevice.prototype.createBuffer = function (...args) {
    const ask = new XMLHttpRequest();
    ask.open("GET", "/use", false);
    ask.send();
    if (ask.responseText === "fail") throw new RangeError("createBuffer failed, size is too large");
    return createBuffer.apply(this, args);
  };
`;

const html = `<!doctype html><script type="module">
import { Kept, Renderer } from "/host.js";
const inflate = (b) => new Response(b.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
async function unzip(blob) {
  const v = new DataView(await blob.arrayBuffer()), out = new Map();
  let end = v.byteLength - 22;
  while (v.getUint32(end, true) !== 0x06054b50) end--;
  for (let i = 0, at = v.getUint32(end + 16, true); i < v.getUint16(end + 10, true); i++) {
    const packed = v.getUint32(at + 20, true), name = v.getUint16(at + 28, true), head = v.getUint32(at + 42, true);
    const start = head + 30 + v.getUint16(head + 26, true) + v.getUint16(head + 28, true), body = blob.slice(start, start + packed);
    out.set(new TextDecoder().decode(new Uint8Array(v.buffer, at + 46, name)), v.getUint16(at + 10, true) ? await inflate(body) : body);
    at += 46 + name + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
  }
  return out;
}
const get = async (url) => (await fetch(url)).blob();
window.run = async (when) => {
  const pkg = await unzip(await get("/package")), voicebank = await get("/voicebank");
  let threads = 0;
  const files = async () => (threads++, { package: pkg, own: new Map([["voicebanks/mini.zip", voicebank]]) });
  const renderer = new Renderer({ files, timeout: 15000, kept: new Kept(), url: "/worker.js", ended() {} });
  renderer.use();
  const phrase = (pitch, progress) => new Promise((resolve) => renderer.want(String(pitch), {
    sample_rate: 48000, length: 24000, outputs: [], timeline: null, parameters: [], state: { voicebank: "mini.zip" },
    notes: [{ start: 0, end: 24000, pitch, velocity: 0.65, phonemes: [], curves: [] }],
  }, { place: () => 0, done: () => resolve("done"), failed: resolve, progress }));
  let armed = false;
  const results = [await phrase(60, (share) => {
    if (armed || share < (when === "running" ? 0.5 : when === "full" ? 0.28 : 0)) return;
    armed = true;
    const ask = new XMLHttpRequest();
    ask.open("GET", "/arm", false);
    ask.send();
  })];
  for (const pitch of [61, 62, 63]) results.push(await phrase(pitch));
  return { results, threads };
};
</script>`;

async function crash(when: "reading" | "running" | "full") {
  const browser = await chromium.launch({ headless: true, args: ["--enable-unsafe-webgpu"] });
  const cdp = await browser.newBrowserCDPSession();
  let armed = false;
  let failures = 0;
  const server = createServer(async (req, res) => {
    const send = (type: string, body: string | Uint8Array) =>
      res.writeHead(200, { "Content-Type": type, "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" }).end(body);
    if (req.url === "/") return send("text/html", html);
    if (req.url === "/host.js") return send("text/javascript", hostJs);
    if (req.url === "/worker.js") return send("text/javascript", hook + workerJs);
    if (req.url === "/package") return send("application/zip", pkg);
    if (req.url === "/voicebank") return send("application/zip", voicebankZip);
    if (req.url === "/arm") armed = true;
    if (req.url === "/use" && armed) {
      armed = false;
      failures++;
      if (when === "full") return send("text/plain", "fail");
      await cdp.send("Browser.crashGpuProcess").catch(() => {});
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
    send("text/plain", "");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${(server.address() as { port: number }).port}/`);
    await page.waitForFunction("window.run");
    const { results, threads } = await page.evaluate((w: string) => (globalThis as any).run(w), when);
    console.log(when === "full" ? "No memory while reading:" : `GPU process killed while ${when}:`, JSON.stringify({ failures, threads, results }));
    if (failures !== 1) throw new Error("The GPU did not fail");
    if (results[0] !== "done" && !/GPU device was lost/.test(results[0])) throw new Error(`Unclear reason: ${results[0]}`);
    if (results.slice(1).some((r: string) => r !== "done")) throw new Error("The renderer did not recover");
  } finally {
    await browser.close();
    server.close();
  }
}

// Each in a browser of its own, as Chromium gives no adapter any more after a few crashes.
await Promise.all([crash("reading"), crash("running"), crash("full")]);
console.log("ALL GPU CRASH CHECKS PASSED!");
