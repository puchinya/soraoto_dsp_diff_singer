/** A voicebank with two of the smallest ONNX models, for tests in a browser. */
import { deflateRawSync } from "node:zlib";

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
/** `deflated` compresses every file, as the archives that people share do. */
export function packZip(entries: { path: string; bytes: Uint8Array }[], deflated = false): Buffer {
  const parts: Uint8Array[] = [];
  const cd: Uint8Array[] = [];
  const u16 = (...v: number[]) => v.flatMap((n) => [n & 255, n >>> 8]);
  const u32 = (...v: number[]) => v.flatMap((n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, n >>> 24]);
  let at = 0;
  for (const e of entries) {
    const name = new TextEncoder().encode(e.path);
    const body = deflated ? deflateRawSync(e.bytes) : e.bytes;
    const head = [...u16(20, 0x800, deflated ? 8 : 0, 0, 0x21), ...u32(crc32(e.bytes), body.length, e.bytes.length), ...u16(name.length, 0)];
    parts.push(Uint8Array.from([...u32(0x04034b50), ...head]), name, body);
    cd.push(Uint8Array.from([...u32(0x02014b50), ...u16(20), ...head, ...u16(0, 0, 0), ...u32(0, at)]), name);
    at += 30 + name.length + body.length;
  }
  const cdSize = cd.reduce((n, b) => n + b.length, 0);
  return Buffer.concat([
    ...parts,
    ...cd,
    Uint8Array.from([...u32(0x06054b50), ...u16(0, 0, entries.length, entries.length), ...u32(cdSize, at), ...u16(0)]),
  ]);
}

export const voicebankZip = packZip([
  { path: "mini/dsconfig.yaml", bytes: new TextEncoder().encode("sample_rate: 44100\nhop_size: 512\nnum_mel_bins: 128\nacoustic: acoustic.onnx\n") },
  { path: "mini/phonemes.txt", bytes: new TextEncoder().encode("SP\nAP\na\ni\nu\ne\no\ns\n") },
  { path: "mini/acoustic.onnx", bytes: acousticOnnx },
  { path: "mini/dsvocoder/vocoder.onnx", bytes: vocoderOnnx },
]);
