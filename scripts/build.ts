/** Builds plugin.wasm, bundles renderer/main.js, and packs dist/diff-singer.soraotoplug (§22.1). */
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";
import { build as esbuild } from "../renderer/node_modules/esbuild/lib/main.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const distDir = path.join(root, "dist");
const ortWasmSrc = path.join(
  root,
  "renderer/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm",
);

const link = (...args: string[]) => args.map((a) => `-Clink-arg=${a}`);
const pluginRustFlags = [
  "-Ctarget-feature=+simd128,+atomics,+bulk-memory",
  ...link("--shared-memory", "--import-memory"),
  "-Crelocation-model=pic",
  ...link("--max-memory=4294967296", "-shared", "--experimental-pic"),
];

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let i = 0; i < 8; i++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
  return n;
});

function crc32(bytes: Uint8Array): number {
  let c = ~0;
  for (const b of bytes) c = (c >>> 8) ^ CRC_TABLE[(c ^ b) & 255];
  return ~c >>> 0;
}

function packZip(entries: { path: string; raw: Uint8Array; method: 0 | 8; crc: number; size: number }[]): Buffer {
  const parts: Uint8Array[] = [];
  const cd: Uint8Array[] = [];
  const u16 = (...v: number[]) => v.flatMap((n) => [n & 255, n >>> 8]);
  const u32 = (...v: number[]) => v.flatMap((n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, n >>> 24]);

  let offset = 0;
  for (const e of entries) {
    const name = new TextEncoder().encode(e.path);
    const head = [...u16(20, 0x800, e.method, 0, 0x21), ...u32(e.crc, e.raw.length, e.size), ...u16(name.length, 0)];
    parts.push(Uint8Array.from([...u32(0x04034b50), ...head]), name, e.raw);
    cd.push(Uint8Array.from([...u32(0x02014b50), ...u16(20), ...head, ...u16(0, 0, 0), ...u32(0, offset)]), name);
    offset += 30 + name.length + e.raw.length;
  }
  const cdSize = cd.reduce((n, b) => n + b.length, 0);
  const eocd = Uint8Array.from([
    ...u32(0x06054b50),
    ...u16(0, 0, entries.length, entries.length),
    ...u32(cdSize, offset),
    ...u16(0),
  ]);
  return Buffer.concat([...parts, ...cd, eocd]);
}

async function buildWasm(): Promise<Uint8Array> {
  const env = {
    ...process.env,
    PATH: `${process.env.HOME}/.cargo/bin:/opt/homebrew/bin:${process.env.PATH ?? ""}`,
    CARGO_ENCODED_RUSTFLAGS: pluginRustFlags.join("\x1f"),
  };
  const code = await new Promise<number | null>((resolve, reject) =>
    spawn("cargo", ["build", "--release", "--target", "wasm32-unknown-unknown", "-Zbuild-std=core"], {
      cwd: root,
      stdio: "inherit",
      env,
    })
      .on("error", reject)
      .on("exit", resolve),
  );
  if (code !== 0) throw new Error(`cargo build failed (${code})`);
  return new Uint8Array(
    await readFile(path.join(root, "target/wasm32-unknown-unknown/release/soraoto_dsp_diff_singer.wasm")),
  );
}

async function bundleRenderer(): Promise<Uint8Array> {
  const ortBundle = path.join(root, "renderer/node_modules/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs");
  const result = await esbuild({
    entryPoints: [path.join(root, "renderer/src/main.ts")],
    bundle: true,
    format: "esm",
    platform: "browser",
    target: "es2023",
    minify: true,
    write: false,
    alias: {
      "onnxruntime-web/webgpu": ortBundle,
    },
    define: {
      "process.env.NODE_ENV": '"production"',
    },
  });
  if (result.outputFiles.length !== 1) throw new Error("Expected single bundled renderer/main.js");
  return result.outputFiles[0].contents;
}

await mkdir(distDir, { recursive: true });
const [wasmBytes, mainJsBytes, ortWasmBytes] = await Promise.all([
  buildWasm(),
  bundleRenderer(),
  readFile(ortWasmSrc).then((b) => new Uint8Array(b)),
]);

// Compress plugin.wasm, renderer/main.js, and ORT WebGPU WASM inside .soraotoplug
const entries = [
  { path: "plugin.wasm", bytes: wasmBytes },
  { path: "renderer/main.js", bytes: mainJsBytes },
  { path: "renderer/ort-wasm-simd-threaded.asyncify.wasm", bytes: ortWasmBytes },
].map(({ path: p, bytes }) => ({
  path: p,
  raw: new Uint8Array(deflateRawSync(bytes, { level: 9 })),
  method: 8 as const,
  crc: crc32(bytes),
  size: bytes.length,
}));

const pkg = packZip(entries);
const outPath = path.join(distDir, "diff-singer.soraotoplug");
await writeFile(outPath, pkg);
await writeFile(path.join(distDir, "plugin.wasm"), wasmBytes);
await writeFile(path.join(distDir, "renderer.main.js"), mainJsBytes);
await copyFile(ortWasmSrc, path.join(distDir, "ort-wasm-simd-threaded.asyncify.wasm"));

const sha256 = createHash("sha256").update(pkg).digest("hex");
console.log(
  JSON.stringify(
    {
      package: outPath,
      bytes: pkg.length,
      sha256,
      entries: entries.map((e) => ({ path: e.path, raw: e.size, packed: e.raw.length })),
    },
    null,
    2,
  ),
);
