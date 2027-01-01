import * as ort from "onnxruntime-web";
import { describe, expect, it, vi } from "vitest";
import { SessionStore } from "./pipeline/sessions.ts";
import { makeNoise, NOISE_INPUT, NOISE_LENGTH, noiseAsInput } from "./onnx-noise.ts";
import type { LoadedVoicebank } from "./voicebank.ts";
import type { WebGpuRuntime } from "./webgpu.ts";

ort.env.wasm.numThreads = 1;

// A small ONNX encoder. Numbers here are below 128, and no message is longer than 16383 bytes.
type Part = number[];
const key = (id: number, wire: number): Part => (id < 16 ? [id * 8 + wire] : [((id * 8 + wire) & 127) | 128, id >> 4]);
const num = (id: number, v: number): Part => [...key(id, 0), v];
const body = (id: number, ...parts: Part[]): Part => {
  const all = parts.flat();
  return [...key(id, 2), ...(all.length < 128 ? [all.length] : [(all.length & 127) | 128, all.length >> 7]), ...all];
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
const model = (content: Part, opset = 15, ...more: Part[]) => Uint8Array.from([...num(1, 8), ...body(7, content), ...body(8, text(1, ""), num(2, opset)), ...more.flat()]);
/** A model with the input x and the output y. */
const simple = (nodes: Part[], opset = 15, rank = 2, type = 1) => model(graph(...nodes, value(11, "x", 1, rank), value(12, "y", type, rank)), opset);
const normalLike = (output = "y", ...attributes: Part[]) => node("RandomNormalLike", ["x"], output, ...(attributes.length ? attributes : [FLOAT]));

const noise = makeNoise(1);
const ortNoise = (numbers: Float32Array) => ({ [NOISE_INPUT]: new ort.Tensor("float32", numbers, [numbers.length]) });
async function run(bytes: Uint8Array, feeds: Record<string, ort.Tensor>, numbers = noise) {
  const { model: changed, left } = noiseAsInput(bytes);
  expect(left).toEqual([]);
  const session = await ort.InferenceSession.create(changed!);
  const { y } = await session.run({ ...feeds, ...ortNoise(numbers) });
  return { data: Array.from(y.data as Float32Array, Number), dims: y.dims };
}
const x = (...dims: number[]) => ({ x: new ort.Tensor("float32", new Float32Array(dims.reduce((a, b) => a * b, 1)), dims) });
const stats = (data: number[]) => {
  const mean = data.reduce((a, b) => a + b, 0) / data.length;
  const [min, max] = data.reduce(([lo, hi], v) => [Math.min(lo, v), Math.max(hi, v)], [Infinity, -Infinity]);
  return { mean, deviation: Math.sqrt(data.reduce((a, b) => a + (b - mean) ** 2, 0) / data.length), min, max };
};
/** Correlation of the numbers from two places on. */
const correlation = (data: number[], from: number, to: number, count: number, step = 1) => {
  let sum = 0;
  for (let i = 0; i < count; i++) sum += data[from + i * step] * data[to + i * step];
  return Math.abs(sum / count);
};

describe("noise of ONNX models", () => {
  it("replaces random nodes by an input, with the same distribution", async () => {
    const normal = simple([normalLike("y", FLOAT, float("mean", 3), float("scale", 2))]);
    const made = await run(normal, x(200, 500));
    expect(made.dims).toEqual([200, 500]);
    expect(made.data.slice(0, 500)).toEqual(Array.from(noise.subarray(0, 500), (v) => Math.fround(Math.fround(v * 2) + 3)));
    expect(stats(made.data).mean).toBeCloseTo(3, 1);
    expect(stats(made.data).deviation).toBeCloseTo(2, 1);
    expect(new Set(made.data).size).toBeGreaterThan(99_000);
    expect(await run(normal, x(200, 500))).toEqual(made);
    expect((await run(normal, x(200, 500), makeNoise(2))).data).not.toEqual(made.data);

    const uniform = await run(simple([node("RandomUniformLike", ["x"], "y", FLOAT, float("low", -1), float("high", 5))]), x(200, 500));
    const { mean, deviation, min, max } = stats(uniform.data);
    expect([mean, deviation].map((v) => Math.round(v * 10))).toEqual([20, Math.round(60 / Math.sqrt(12))]);
    expect([min >= -1, min < -0.99, max > 4.99, max < 5]).toEqual([true, true, true, true]);

    const chance = simple([node("Constant", [], "p", [...text(1, "value"), ...body(5, num(2, 1), body(9, [...new Uint8Array(Float32Array.of(0.25).buffer)])), ...num(20, 4)]), node("Add", ["x", "p"], "q"), node("Bernoulli", ["q"], "y")]);
    expect(stats((await run(chance, x(200, 500))).data)).toMatchObject({ mean: expect.closeTo(0.25, 1), min: 0, max: 1 });
  });

  it("keeps a uniform number below the upper limit", async () => {
    const largest = new Float32Array(NOISE_LENGTH).fill(9);
    for (const [low, high] of [[0, 1], [-1, 5], [-3, 0], [-5, -2]]) {
      const { data } = await run(simple([node("RandomUniformLike", ["x"], "y", FLOAT, float("low", low), float("high", high))]), x(1, 1), largest);
      expect(data[0]).toBeLessThan(high);
      expect(data[0]).toBeCloseTo(high, 5);
    }
  });

  it("keeps it there with 16 bits too", async () => {
    const largest = new Float32Array(NOISE_LENGTH).fill(9);
    const back = node("Cast", ["n"], "y", int("to", 1));
    for (const [low, high] of [[0, 1], [-1, 5], [-3, 0], [-5, -2], [0, 0.3]]) {
      const attributes = [float("low", low), float("high", high)];
      const short = await run(simple([node("RandomUniformLike", ["x"], "n", int("dtype", 10), ...attributes), back]), x(1, 1), largest);
      const ofInput = await run(simple([node("Cast", ["x"], "s", int("to", 10)), node("RandomUniformLike", ["s"], "n", ...attributes), back]), x(1, 1), largest);
      for (const { data } of [short, ofInput]) {
        expect(data[0]).toBeLessThan(high);
        expect(data[0]).toBeCloseTo(high, 2);
      }
    }
  });

  it("keeps a narrow range of an input whose type is not written", async () => {
    const attributes = [float("low", 1000), float("high", 1000.25)];
    const { data } = await run(simple([node("RandomUniformLike", ["x"], "y", ...attributes)]), x(100, 100));
    expect(data).toEqual((await run(simple([node("RandomUniformLike", ["x"], "y", FLOAT, ...attributes)]), x(100, 100))).data);
    expect(stats(data).mean).toBeCloseTo(1000.125, 2);
  });

  it("does not repeat the noise within a tensor, also if a sample needs many numbers", async () => {
    // The vocoder of a real voicebank: 180 frames of 512 samples with 9 harmonics.
    const samples = 180 * 512;
    const { data } = await run(simple([normalLike()], 15, 3), x(1, samples, 9));
    for (const lag of [1, 2, 512, samples / 9, samples / 3, samples / 2]) {
      for (const other of [0, 1, 8]) expect(correlation(data, 0, lag * 9 + other, samples / 2, 9)).toBeLessThan(0.03);
    }
  });

  it("keeps the noise of a frame when the phrase gets longer", async () => {
    const random = simple([normalLike()], 15, 4);
    const [short, long] = [await run(random, x(1, 1, 128, 300)), await run(random, x(1, 1, 128, 301))];
    for (const bin of [0, 1, 127]) expect(long.data.slice(bin * 301, bin * 301 + 300)).toEqual(short.data.slice(bin * 300, (bin + 1) * 300));
  });

  it("gives each node other numbers", async () => {
    const { data } = await run(simple([normalLike("a"), normalLike("b"), node("Concat", ["a", "b"], "y", int("axis", 0))]), x(1, 5000));
    for (let lag = -20; lag <= 20; lag++) expect(correlation(data, 50, 5050 + lag, 4900)).toBeLessThan(0.06);
    // Nor the same ones in rows near each other.
    const rows = await run(simple([normalLike("a"), normalLike("b"), node("Concat", ["a", "b"], "y", int("axis", 0))]), x(20, 1000));
    for (let row = 0; row < 20; row++) expect(correlation(rows.data, 5050, (20 + row) * 1000 + 50, 900)).toBeLessThan(0.15);
  });

  it("takes every shape and type", async () => {
    for (const dims of [[], [0], [3], [1, 0, 5], [5, 0], [2, 3, 4, 5]]) {
      expect((await run(simple([normalLike()], 15, dims.length), x(...dims))).dims).toEqual(dims);
    }
    // Of a fixed shape, whose numbers are packed or not.
    for (const list of [[...num(8, 2), ...num(8, 3)], body(8, [2, 3])]) {
      const fixed = simple([node("RandomNormal", [], "y", [...text(1, "shape"), ...list, ...num(20, 7)])]);
      expect((await run(fixed, x(1, 1))).dims).toEqual([2, 3]);
    }
    // Of the type of the input, and of 64 bits.
    const first = Array.from(noise.subarray(0, 3));
    expect((await run(simple([node("RandomNormalLike", ["x"], "y")]), x(1, 3))).data).toEqual(first);
    expect((await run(simple([normalLike("y", int("dtype", 11))], 15, 2, 11), x(1, 3))).data).toEqual(first);
    for (const opset of [11, 12, 13, 14, 17, 18, 21]) expect((await run(simple([normalLike()], opset), x(1, 3))).data).toEqual(first);
  });

  it("also replaces nodes in the graphs of If and Loop, with other numbers in each round", async () => {
    const branch = (name: string) => [...text(1, name), ...body(6, graph(normalLike(name), value(12, name, 1, 2))), ...num(20, 5)];
    const choice = model(graph(node("If", ["c"], "y", branch("then_branch"), branch("else_branch")), value(11, "x", 1, 2), value(11, "c", 9, 0), value(12, "y", 1, 2)));
    expect((await run(choice, { ...x(2, 3), c: new ort.Tensor("bool", [true], []) })).dims).toEqual([2, 3]);

    const round = graph(node("Identity", ["on"], "still"), normalLike("n"), value(11, "i", 7, 0), value(11, "on", 9, 0), value(12, "still", 9, 0), value(12, "n", 1, 2));
    const loop = model(graph(node("Loop", ["count", ""], "y", [...text(1, "body"), ...body(6, round), ...num(20, 5)]), value(11, "x", 1, 2), value(11, "count", 7, 0), value(12, "y", 1, 3)));
    const { data, dims } = await run(loop, { ...x(1, 1000), count: new ort.Tensor("int64", [4n], []) });
    expect(dims).toEqual([4, 1, 1000]);
    const unlike = (numbers: number[], rounds: number) => {
      for (let a = 0; a < rounds; a++) for (let b = a + 1; b < rounds; b++) for (let lag = -3; lag <= 3; lag++) expect(correlation(numbers, a * 1000 + 10, b * 1000 + 10 + lag, 980)).toBeLessThan(0.17);
    };
    unlike(data, 4);

    // A loop in a loop.
    const outer = graph(node("Identity", ["on2"], "still2"), node("Loop", ["count", ""], "m", [...text(1, "body"), ...body(6, round), ...num(20, 5)]), value(11, "j", 7, 0), value(11, "on2", 9, 0), value(12, "still2", 9, 0), value(12, "m", 1, 3));
    const nested = model(graph(node("Loop", ["count", ""], "y", [...text(1, "body"), ...body(6, outer), ...num(20, 5)]), value(11, "x", 1, 2), value(11, "count", 7, 0), value(12, "y", 1, 4)));
    const both = await run(nested, { ...x(1, 1000), count: new ort.Tensor("int64", [3n], []) });
    expect(both.dims).toEqual([3, 3, 1, 1000]);
    unlike(both.data, 9);
  });

  it("makes the noise from the seed and the model, not from what ran before", async () => {
    const random = simple([normalLike()]);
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
    // Names a model whose noise stays as it is.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const old = { ...vb, archive: { readBytes: async () => simple([normalLike()], 10) } } as unknown as LoadedVoicebank;
    await new SessionStore(runtime, old).load(tools, 1);
    expect(warn.mock.calls.map(String)).toEqual(["a", "v"].map((path) => `${path} may give another sound each time, because of these ONNX nodes: RandomNormalLike`));
    warn.mockRestore();
    // A longer phrase begins with the same noise, and so does another thread.
    expect((await make(store, "acoustic", 1, 20)).slice(0, 10)).toEqual(first);
    expect(await make(new SessionStore(runtime, vb), "acoustic", 1)).toEqual(first);
  });

  it("leaves other models as they are, and names the random nodes that it cannot replace", () => {
    const untouched = (nodes: Part[], left: string[], opset?: number, ...more: Part[]) =>
      expect(noiseAsInput(model(graph(...nodes, value(11, "x", 1, 2), value(12, "y", 1, 2)), opset, ...more))).toEqual({ model: null, left });
    untouched([node("Identity", ["x"], "y")], []);
    untouched([[...body(1, text(1, "x"), text(2, "y"), text(4, "RandomNormalLike"), text(7, "com.example"))]], []);
    untouched([normalLike()], ["RandomNormalLike"], 10);
    untouched([node("RandomNormalLike", ["x"], "y")], ["RandomNormalLike"], 14);
    untouched([node("Multinomial", ["x"], "y")], ["Multinomial"]);
    untouched([node("Dropout", ["x", "", "training"], "y")], ["Dropout"]);
    untouched([node("Dropout", ["x"], "y")], []);
    const inner = [...text(1, "body"), ...body(6, graph(normalLike("n"), value(11, "s", 1, 1))), ...num(20, 5)];
    untouched([node("Scan", ["x"], "y", inner)], ["RandomNormalLike"]);
    const inFunction = normalLike();
    inFunction[0] = 7 * 8 + 2;
    untouched([node("Identity", ["x"], "y")], ["RandomNormalLike"], 15, body(25, inFunction));
  });

  it("leaves it to ONNX Runtime to say what is wrong with a damaged model", () => {
    const whole = simple([normalLike("y", FLOAT, float("mean", 3))]);
    for (let i = 0; i < whole.length; i++) {
      noiseAsInput(whole.subarray(0, i));
      for (const wrong of [0, 1, 127, 255]) noiseAsInput(whole.with(i, wrong));
    }
    expect(noiseAsInput(whole.subarray(0, 20))).toEqual({ model: null, left: [] });
    expect(noiseAsInput(new TextEncoder().encode("no model"))).toEqual({ model: null, left: [] });
  });
});
