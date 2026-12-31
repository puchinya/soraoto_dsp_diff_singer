import * as ort from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import { SessionStore } from "./pipeline/sessions.ts";
import { NOISE_INPUT, noiseAsInput } from "./onnx-noise.ts";
import { DeterministicRng } from "./rng.ts";
import type { LoadedVoicebank } from "./voicebank.ts";
import type { WebGpuRuntime } from "./webgpu.ts";

ort.env.wasm.numThreads = 1;

// A small ONNX encoder. Numbers here are below 128, and no message is longer than 16383 bytes.
type Part = number[];
const num = (id: number, v: number): Part => (id < 16 ? [id * 8, v] : [((id * 8) & 127) | 128, id >> 4, v]);
const body = (id: number, ...parts: Part[]): Part => {
  const all = parts.flat();
  return [id * 8 + 2, ...(all.length < 128 ? [all.length] : [(all.length & 127) | 128, all.length >> 7]), ...all];
};
const text = (id: number, s: string) => body(id, [...new TextEncoder().encode(s)]);
const f32 = (id: number, v: number): Part => [id * 8 + 5, ...new Uint8Array(Float32Array.of(v).buffer)];
const node = (op: string, inputs: string[], output: string, ...attributes: Part[]) =>
  body(1, ...inputs.map((i) => text(1, i)), text(2, output), text(4, op), ...attributes.map((a) => body(5, a)));
const float = (name: string, v: number) => [...text(1, name), ...f32(2, v), ...num(20, 1)];
const int = (name: string, v: number) => [...text(1, name), ...num(3, v), ...num(20, 2)];
const FLOAT = int("dtype", 1);
const value = (id: number, name: string, type: number, rank: number) =>
  body(id, text(1, name), body(2, body(1, num(1, type), body(2, ...Array.from({ length: rank }, (_, i) => body(1, text(2, `${name}${i}`)))))));
const graph = (...parts: Part[]) => [...parts.flat(), ...text(2, "g")];
const model = (content: Part) => Uint8Array.from([...num(1, 8), ...body(7, content), ...body(8, text(1, ""), num(2, 15))]);
/** A model with the input x and the output y. */
const simple = (...nodes: Part[]) => model(graph(...nodes, value(11, "x", 1, 2), value(12, "y", 1, 2)));

const noise = (length: number, seed = 1) => new DeterministicRng(seed).fillNormal(new Float32Array(length));
async function run(bytes: Uint8Array, feeds: Record<string, ort.Tensor>, numbers?: Float32Array) {
  const session = await ort.InferenceSession.create(bytes);
  const all = numbers ? { ...feeds, [NOISE_INPUT]: new ort.Tensor("float32", numbers, [numbers.length]) } : feeds;
  const { y } = await session.run(all);
  return { data: Array.from(y.data as Float32Array), dims: y.dims };
}
const x = (rows: number, columns: number) => ({ x: new ort.Tensor("float32", new Float32Array(rows * columns), [rows, columns]) });
const stats = (data: number[]) => {
  const mean = data.reduce((a, b) => a + b, 0) / data.length;
  return { mean, deviation: Math.sqrt(data.reduce((a, b) => a + (b - mean) ** 2, 0) / data.length), min: Math.min(...data), max: Math.max(...data) };
};

describe("noise of ONNX models", () => {
  it("replaces random nodes by an input, with the same distribution", async () => {
    const normal = noiseAsInput(simple(node("RandomNormalLike", ["x"], "y", FLOAT, float("mean", 3), float("scale", 2))))!;
    const made = await run(normal, x(100, 200), noise(20000));
    expect(made.dims).toEqual([100, 200]);
    expect(made.data.slice(0, 3).map((v) => +v.toFixed(4))).toEqual([...noise(3)].map((v) => +(v * 2 + 3).toFixed(4)));
    expect(stats(made.data).mean).toBeCloseTo(3, 1);
    expect(stats(made.data).deviation).toBeCloseTo(2, 1);
    expect(await run(normal, x(100, 200), noise(20000))).toEqual(made);
    expect((await run(normal, x(100, 200), noise(20000, 2))).data).not.toEqual(made.data);

    const uniform = await run(noiseAsInput(simple(node("RandomUniformLike", ["x"], "y", FLOAT, float("low", -1), float("high", 5))))!, x(100, 200), noise(20000));
    const { mean, deviation, min, max } = stats(uniform.data);
    expect([mean, deviation].map((v) => Math.round(v * 10))).toEqual([20, Math.round(60 / Math.sqrt(12))]);
    expect([min > -1.001, min < -0.99, max > 4.99, max < 5.001]).toEqual([true, true, true, true]);

    // Of a fixed shape, whose numbers are packed or not. The defaults are 0 and 1.
    const shapes = [[...num(8, 2), ...num(8, 3)], body(8, [2, 3])];
    for (const list of shapes) {
      const fixed = noiseAsInput(simple(node("RandomNormal", [], "y", [...text(1, "shape"), ...list, ...num(20, 7)])))!;
      expect(await run(fixed, x(1, 1), noise(6))).toEqual({ data: Array.from(noise(6)), dims: [2, 3] });
    }
  });

  it("gives each node other numbers, and begins again when the noise ends", async () => {
    const two = noiseAsInput(simple(node("RandomNormalLike", ["x"], "a", FLOAT), node("RandomNormalLike", ["x"], "b", FLOAT), node("Sub", ["a", "b"], "y")))!;
    expect((await run(two, x(1, 50), noise(1000))).data.every((v) => Math.abs(v) > 1e-6)).toBe(true);
    const one = noiseAsInput(simple(node("RandomNormalLike", ["x"], "y", FLOAT)))!;
    expect((await run(one, x(1, 5), noise(2))).data).toEqual([0, 1, 0, 1, 0].map((i) => noise(2)[i]));
  });

  it("also replaces nodes in the graphs of other nodes", async () => {
    const branch = (name: string) => [...text(1, name), ...body(6, graph(node("RandomNormalLike", ["x"], name, FLOAT), value(12, name, 1, 2))), ...num(20, 5)];
    const inner = model(graph(node("If", ["c"], "y", branch("then_branch"), branch("else_branch")), value(11, "x", 1, 2), value(11, "c", 9, 0), value(12, "y", 1, 2)));
    const changed = noiseAsInput(inner)!;
    const made = await run(changed, { ...x(2, 3), c: new ort.Tensor("bool", [true], []) }, noise(6));
    expect(made).toEqual({ data: Array.from(noise(6)), dims: [2, 3] });
  });

  it("makes the noise from the seed and the model, not from what ran before", async () => {
    const random = simple(node("RandomNormalLike", ["x"], "y", FLOAT));
    const runtime = { ort, createSession: (bytes: Uint8Array) => ort.InferenceSession.create(bytes) } as unknown as WebGpuRuntime;
    const vb = { config: { acousticPath: "a", vocoderPath: "v", hopSize: 4 }, archive: { readBytes: async () => random } } as unknown as LoadedVoicebank;
    const tools = { signal: new AbortController().signal, progress: () => {} };
    const store = new SessionStore(runtime, vb);
    const make = async (from: SessionStore, which: "acoustic" | "vocoder", seed: number, columns = 10) =>
      Array.from((await (await from.load(tools, seed))[which].run(x(1, columns) as never)).y.data as Float32Array);
    const first = await make(store, "acoustic", 1);
    expect(new Set(first).size).toBe(10);
    expect(await make(store, "vocoder", 1)).not.toEqual(first);
    expect(await make(store, "acoustic", 2)).not.toEqual(first);
    // A longer phrase begins with the same noise, and so does another thread.
    expect((await make(store, "acoustic", 1, 20)).slice(0, 10)).toEqual(first);
    expect(await make(new SessionStore(runtime, vb), "acoustic", 1)).toEqual(first);
  });

  it("leaves other models as they are", () => {
    expect(noiseAsInput(simple(node("Identity", ["x"], "y")))).toBeNull();
    // Not 32-bit floats, or of a type that is not written there.
    expect(noiseAsInput(simple(node("RandomNormalLike", ["x"], "y", int("dtype", 10))))).toBeNull();
    expect(noiseAsInput(simple(node("RandomNormalLike", ["x"], "y")))).toBeNull();
    // ONNX Runtime says what is wrong with a damaged one.
    expect(noiseAsInput(simple(node("RandomNormalLike", ["x"], "y", FLOAT)).subarray(0, 20))).toBeNull();
    expect(noiseAsInput(new TextEncoder().encode("no model"))).toBeNull();
  });
});
