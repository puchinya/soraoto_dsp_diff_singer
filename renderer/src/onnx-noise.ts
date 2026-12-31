/** Makes the noise of an ONNX model an input, as nodes like RandomNormalLike give other values in each run (§31.16). */
import { DeterministicRng } from "./rng.ts";

/** Name of the input that replaces the random nodes: `NOISE_LENGTH` standard normal numbers. */
export const NOISE_INPUT = "soraoto_noise";
/** A prime number. A row of a random tensor meets the same numbers again only after so many rows. */
export const NOISE_LENGTH = 1_048_573;

export const makeNoise = (seed: number) => new DeterministicRng(seed).fillNormal(new Float32Array(NOISE_LENGTH));

/** Where a row, a random node and a round of a loop begin in the noise. A row begins at the golden section of the length
 *  after the last one, which keeps rows that lie near each other far apart. */
const ROW_STRIDE = 648_055;
const NODE_STRIDE = 379_177;
const ROUND_STRIDE = 230_767;

const FLOAT = 1;
const INT32 = 6;
const INT64 = 7;
/** 16, 32 and 64 bits. */
const FLOAT_TYPES = [10, FLOAT, 11];

class Damaged extends Error {}

/** Pieces of a message, which are joined only once, as a model may have hundreds of megabytes. */
type Parts = Uint8Array[];

interface Field {
  id: number;
  wire: number;
  /** The whole field, to be copied as it is. */
  raw: Uint8Array;
  /** The number of a varint, or else 0. */
  number: number;
  /** The content of a text, message or packed list, or of a number of 4 or 8 bytes. */
  body: Uint8Array;
}

/** The fields of a protobuf message, without copies. */
function readFields(message: Uint8Array): Field[] {
  const fields: Field[] = [];
  let at = 0;
  const varint = () => {
    let value = 0n;
    for (let shift = 0n; ; shift += 7n) {
      const byte = message[at++];
      if (byte === undefined) throw new Damaged();
      value |= BigInt(byte & 127) << shift;
      if (byte < 128) return Number(BigInt.asIntN(64, value));
    }
  };
  while (at < message.length) {
    const start = at;
    const key = varint();
    const wire = key & 7;
    let number = 0;
    let bodyStart = at;
    if (wire === 0) number = varint();
    else {
      const length = wire === 2 ? varint() : wire === 5 ? 4 : wire === 1 ? 8 : -1;
      bodyStart = at;
      at += length;
      if (length < 0 || at > message.length) throw new Damaged();
    }
    fields.push({ id: Math.floor(key / 8), wire, raw: message.subarray(start, at), number, body: message.subarray(bodyStart, at) });
  }
  return fields;
}

const lengthOf = (parts: Parts) => parts.reduce((n, p) => n + p.length, 0);

function join(parts: Parts): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(lengthOf(parts));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

function varintBytes(value: number): Uint8Array {
  const out: number[] = [];
  let rest = BigInt.asUintN(64, BigInt(value));
  for (; rest > 127n; rest >>= 7n) out.push(Number(rest & 127n) | 128);
  return Uint8Array.from([...out, Number(rest)]);
}

const num = (id: number, value: number): Parts => [varintBytes(id * 8), varintBytes(value)];
const message = (id: number, body: Parts): Parts => [varintBytes(id * 8 + 2), varintBytes(lengthOf(body)), ...body];
const text = (id: number, value: string) => message(id, [new TextEncoder().encode(value)]);
const readText = (body: Uint8Array | undefined) => new TextDecoder().decode(body);

/** AttributeProto: name 1, i 3, t 5, type 20 (INT is 2, TENSOR is 4). */
const intAttribute = (name: string, value: number): Parts => [...text(1, name), ...num(3, value), ...num(20, 2)];

/** NodeProto: input 1, output 2, op_type 4, attribute 5. */
const node = (op: string, inputs: string[], output: string, ...attributes: Parts[]): Parts =>
  message(1, [...inputs.flatMap((i) => text(1, i)), ...text(2, output), ...text(4, op), ...attributes.flatMap((a) => message(5, a))]);

/** A Constant node. TensorProto: dims 1, data_type 2, raw_data 9. */
function constant(output: string, values: BigInt64Array | Int32Array | Float32Array, dims: number[] = []): Parts {
  const type = values instanceof Float32Array ? FLOAT : values instanceof Int32Array ? INT32 : INT64;
  const data = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  const tensor = [...dims.flatMap((d) => num(1, d)), ...num(2, type), ...message(9, [data])];
  return node("Constant", [], output, [...text(1, "value"), ...message(5, tensor), ...num(20, 4)]);
}

/** The largest number below another one, of 16 or 32 bits. */
function below(value: number, bits: 16 | 32): number {
  const [digits, smallest] = bits === 16 ? [10, -14] : [23, -126];
  if (value === 0) return -(2 ** (smallest - digits));
  let exponent = Math.max(Math.floor(Math.log2(Math.abs(value))), smallest);
  // Below a power of two, the numbers lie closer together.
  if (value === 2 ** exponent && exponent > smallest) exponent--;
  const step = 2 ** (exponent - digits);
  return (Math.ceil(value / step) - 1) * step;
}

interface Place {
  /** Version of the standard operators. */
  opset: number;
  /** The number of this random node in the model. */
  index: number;
  /** Values that count the rounds of the loops around it. */
  rounds: string[];
}

/** Standard ONNX nodes that give the same distribution as a random node, out of the noise input.
 *  "none" if it is no random node, and "left" if it is one that cannot be replaced. */
function withoutChance(fields: Field[], { opset, index, rounds }: Place): Parts | "none" | "left" {
  const texts = (id: number) => fields.filter((f) => f.id === id).map((f) => readText(f.body));
  const [op = ""] = texts(4);
  if (!["", "ai.onnx"].includes(texts(7)[0] ?? "")) return "none";
  // Dropout is random only in training, which its third input tells.
  if (op === "Multinomial" || (op === "Dropout" && texts(1)[2])) return "left";
  const random = /^(?:Random(Normal|Uniform)(Like)?|Bernoulli)$/.exec(op);
  if (!random) return "none";
  /** Undefined for Bernoulli, which gives 1 with the chance in its input, and else 0. */
  const kind = random[1] as "Normal" | "Uniform" | undefined;
  const ofInput = op.endsWith("Like") || !kind;

  const attributes = new Map(
    fields.filter((f) => f.id === 5).map(({ body }) => {
      const attribute = readFields(body);
      return [readText(attribute.find((f) => f.id === 1)?.body), attribute];
    }),
  );
  const floatOf = (name: string, fallback: number) => {
    const body = attributes.get(name)?.find((f) => f.id === 2 && f.wire === 5)?.body;
    return body ? new DataView(body.buffer, body.byteOffset, 4).getFloat32(0, true) : fallback;
  };
  // Without `dtype`, the type is that of the input, which is not known here.
  const type = attributes.get("dtype")?.find((f) => f.id === 3)?.number ?? (ofInput ? null : FLOAT);
  // Range is there from version 11 on, and CastLike from 15 on.
  if (opset < 11 || (type === null && opset < 15)) return "left";
  if (type !== null && kind && !FLOAT_TYPES.includes(type)) return "left";

  const [output] = texts(2);
  const [input] = texts(1);
  const own = (name: string) => `${NOISE_INPUT}/${index}/${name}`;
  const nodes: Parts = [];
  /** Adds a node, and gives the name of its output. */
  const add = (name: string, op: string, inputs: string[], ...with_: Parts[]) => {
    nodes.push(...node(op, inputs, own(name), ...with_));
    return own(name);
  };
  const value = (name: string, values: BigInt64Array | Int32Array | Float32Array, dims?: number[]) => {
    nodes.push(...constant(own(name), values, dims));
    return own(name);
  };
  const int = (name: string, v: number) => value(name, BigInt64Array.of(BigInt(v)));
  const ints = (name: string, v: number[]) => value(name, BigInt64Array.from(v, BigInt), [v.length]);
  const float = (name: string, v: number) => value(name, Float32Array.of(v));

  // The list of integers is packed or not.
  const dims = (attributes.get("shape") ?? []).filter((f) => f.id === 8).flatMap((f) => (f.wire === 0 ? [f.number] : [...unpack(f.body)]));
  const shape = ofInput ? add("shape", "Shape", [input]) : ints("shape", dims);
  // The tensor as rows of its last dimension. The two ones give a number without dimensions a row, too.
  const full = add("full", "Concat", [ints("ones", [1, 1]), shape], intAttribute("axis", 0));
  const last = ints("last", [-1]);
  const outer = add("outer", "Slice", [full, ints("zeros", [0]), last]);
  const zero = int("zero", 0);
  const one = int("one", 1);
  const rows = add("rows", "ReduceProd", [outer], intAttribute("keepdims", 0));
  const columns = add("columns", "Gather", [full, int("end", -1)]);

  // A number depends on its row and column, not on the size of the tensor: a longer phrase keeps the noise of its beginning.
  let start = int("node", (index * NODE_STRIDE) % NOISE_LENGTH);
  let stride = 1;
  rounds.forEach((round, i) => {
    // Another stride for each loop around the node, so that the rounds of two loops do not meet.
    stride = (stride * ROUND_STRIDE) % NOISE_LENGTH;
    const far = add(`far${i}`, "Mul", [round, int(`stride${i}`, stride)]);
    start = add(`start${i}`, "Add", [start, far]);
  });
  const rowPlaces = add("rowPlaces", "Mul", [add("rowNumbers", "Range", [zero, rows, one]), int("rowStride", ROW_STRIDE)]);
  const rowStarts = add("rowStarts", "Mod", [add("rowSums", "Add", [rowPlaces, start]), int("length", NOISE_LENGTH)]);
  const toInt32 = intAttribute("to", INT32);
  const columnShape = add("columnShape", "Concat", [add("rowCount", "Shape", [rowStarts]), ints("single", [1])], intAttribute("axis", 0));
  const perRow = add("perRow", "Reshape", [add("rowStarts32", "Cast", [rowStarts], toInt32), columnShape]);
  const perColumn = add("perColumn", "Cast", [add("columnNumbers", "Range", [zero, columns, one])], toInt32);
  const places = add("places", "Mod", [add("sums", "Add", [perRow, perColumn]), value("length32", Int32Array.of(NOISE_LENGTH))]);
  const table = add("table", "Gather", [NOISE_INPUT, places]);
  const normal = add("normal", "Reshape", [table, shape], ...(opset >= 14 ? [intAttribute("allowzero", 1)] : []));

  let result: string;
  if (kind === "Normal") {
    result = add("scaled", "Mul", [normal, float("scale", floatOf("scale", 1))]);
    result = add("made", "Add", [result, float("mean", floatOf("mean", 0))]);
  } else {
    // The distribution function of a normal number is uniform: erf(x / sqrt(2)) lies evenly between -1 and 1.
    const [low, high] = kind ? [floatOf("low", 0), floatOf("high", 1)] : [0, 1];
    const even = add("even", "Erf", [add("narrow", "Mul", [normal, float("half", Math.SQRT1_2)])]);
    result = add("scaled", "Mul", [even, float("scale", (high - low) / 2)]);
    result = add("moved", "Add", [result, float("middle", (high + low) / 2)]);
    // Models compare it with `high`, which it never reaches, also when it is made shorter.
    result = add("made", "Min", [result, float("largest", below(high, type === 10 && kind ? 16 : 32))]);
    if (kind && type === null) {
      // The type of the input may have 16 bits: only then can a number become `high` in it.
      const typed = add("typed", "Cast", [add("short", "CastLike", [result, input])], intAttribute("to", FLOAT));
      result = add("limited", "Where", [add("fits", "Less", [typed, float("high", high)]), typed, float("largest16", below(high, 16))]);
    }
    if (!kind) result = add("chosen", "Less", [result, add("chance", "Cast", [input], intAttribute("to", FLOAT))]);
  }
  nodes.push(...(type === null ? node("CastLike", [result, input], output) : node("Cast", [result], output, intAttribute("to", type))));
  return nodes;
}

function* unpack(list: Uint8Array) {
  let value = 0;
  let unit = 1;
  for (const byte of list) {
    value += (byte & 127) * unit;
    unit *= 128;
    if (byte < 128) {
      yield value;
      value = 0;
      unit = 1;
    }
  }
}

export interface WithNoise {
  /** The model with the input `NOISE_INPUT`, or null if none of its random nodes was replaced. */
  model: Uint8Array | null;
  /** Random nodes that are still there: they give other values in each run. */
  left: string[];
}

/** Replaces the random nodes of a model. A damaged model stays as it is: ONNX Runtime then says what is wrong. */
export function noiseAsInput(model: Uint8Array): WithNoise {
  try {
    return replaceRandomNodes(model);
  } catch (e) {
    if (e instanceof Damaged) return { model: null, left: [] };
    throw e;
  }
}

function replaceRandomNodes(model: Uint8Array): WithNoise {
  // ModelProto: graph 7, opset_import 8 (domain 1, version 2), functions 25.
  const fields = readFields(model);
  let opset = 1;
  for (const { body } of fields.filter((f) => f.id === 8)) {
    const imported = readFields(body);
    if (["", "ai.onnx"].includes(readText(imported.find((f) => f.id === 1)?.body))) opset = imported.find((f) => f.id === 2)?.number ?? 1;
  }
  const left: string[] = [];
  let index = 0;

  const changeNodes = (graph: Uint8Array, nodeId: number, rounds: string[] | null) =>
    change(readFields(graph), nodeId, (body) => {
      const nodeFields = readFields(body);
      const op = readText(nodeFields.find((f) => f.id === 4)?.body);
      const made = withoutChance(nodeFields, { opset: rounds ? opset : 0, index, rounds: rounds ?? [] });
      if (made === "left") left.push(op);
      else if (made !== "none") {
        index++;
        return made;
      }
      // Attributes with the graphs of If, Loop and Scan: g is 6. The first input (11) of the graph of Loop counts the rounds. Scan has no such number.
      const changed: Parts | null = change(nodeFields, 5, (attribute) => {
        const inner = change(readFields(attribute), 6, (g) => {
          const counter = op === "Loop" && readFields(g).find((f) => f.id === 11);
          const within = rounds && op !== "Scan" ? (counter ? [...rounds, readText(readFields(counter.body).find((f) => f.id === 1)?.body)] : rounds) : null;
          const graphParts = changeNodes(g, 1, within);
          return graphParts && message(6, graphParts);
        });
        return inner && message(5, inner);
      });
      return changed && message(nodeId, changed);
    });

  // The nodes (7) of a function do not see the inputs of the model.
  for (const { body } of fields.filter((f) => f.id === 25)) changeNodes(body, 7, null);
  const parts = change(fields, 7, (graph) => {
    const changed = changeNodes(graph, 1, []);
    // ValueInfoProto: name 1, type 2. TypeProto: tensor_type 1. Tensor: elem_type 1, shape 2. Shape: dim 1. Dimension: dim_value 1.
    const type = message(1, [...num(1, FLOAT), ...message(2, message(1, num(1, NOISE_LENGTH)))]);
    return changed && message(7, [...changed, ...message(11, [...text(1, NOISE_INPUT), ...message(2, type)])]);
  });
  return { model: parts && join(parts), left };
}

/** The pieces of a message with some fields replaced by what `make` gives for their content, or null if it gives nothing for any. */
function change(fields: Field[], id: number, make: (body: Uint8Array) => Parts | null): Parts | null {
  let changed = false;
  const parts = fields.flatMap((field) => {
    const made = field.id === id ? make(field.body) : null;
    if (made) changed = true;
    return made ?? [field.raw];
  });
  return changed ? parts : null;
}
