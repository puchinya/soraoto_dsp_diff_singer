/** Makes the noise of an ONNX model an input, as nodes like RandomNormalLike give other values in each run (§31.16). */

/** Name of the input that replaces the random nodes: standard normal numbers of any count. */
export const NOISE_INPUT = "soraoto_noise";

const FLOAT = 1;
const INT64 = 7;
/** Every random node begins at another place of the noise. */
const NODE_STRIDE = 100_003;

class Damaged extends Error {}

interface Field {
  id: number;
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
    fields.push({ id: Math.floor(key / 8), raw: message.subarray(start, at), number, body: message.subarray(bodyStart, at) });
  }
  return fields;
}

function concat(parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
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

const num = (id: number, value: number) => concat([varintBytes(id * 8), varintBytes(value)]);
const bytes = (id: number, body: Uint8Array) => concat([varintBytes(id * 8 + 2), varintBytes(body.length), body]);
const text = (id: number, value: string) => bytes(id, new TextEncoder().encode(value));
const readText = (body: Uint8Array) => new TextDecoder().decode(body);

/** NodeProto: input 1, output 2, op_type 4, attribute 5. */
const node = (op: string, inputs: string[], output: string, attributes: Uint8Array[] = []) =>
  bytes(1, concat([...inputs.map((i) => text(1, i)), text(2, output), text(4, op), ...attributes.map((a) => bytes(5, a))]));

/** A Constant node. AttributeProto: name 1, t 5, type 20 (TENSOR is 4). TensorProto: dims 1, data_type 2, raw_data 9. */
function constant(output: string, values: BigInt64Array | Float32Array, dims: number[]) {
  const data = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  const tensor = concat([...dims.map((d) => num(1, d)), num(2, values instanceof Float32Array ? FLOAT : INT64), bytes(9, data)]);
  return node("Constant", [], output, [concat([text(1, "value"), bytes(5, tensor), num(20, 4)])]);
}
const integer = (output: string, value: number) => constant(output, BigInt64Array.of(BigInt(value)), []);
const float = (output: string, value: number) => constant(output, Float32Array.of(value), []);

/** Standard ONNX nodes that give the same distribution as a random node, out of the noise input. Null if it is no such node of 32-bit floats. */
function withoutChance(nodeBody: Uint8Array, count: number): Uint8Array | null {
  const fields = readFields(nodeBody);
  const texts = (id: number) => fields.filter((f) => f.id === id).map((f) => readText(f.body));
  const op = /^Random(Normal|Uniform)(Like)?$/.exec(texts(4)[0] ?? "");
  if (!op) return null;

  const attributes = new Map(
    fields.filter((f) => f.id === 5).map(({ body }) => {
      const attribute = readFields(body);
      return [readText(attribute.find((f) => f.id === 1)!.body), attribute];
    }),
  );
  const floatOf = (name: string, fallback: number) => {
    const body = attributes.get(name)?.find((f) => f.id === 2)?.body;
    return body ? new DataView(body.buffer, body.byteOffset, 4).getFloat32(0, true) : fallback;
  };
  // Without `dtype`, RandomNormalLike has the type of its input, which is not known here.
  const type = attributes.get("dtype")?.find((f) => f.id === 3)?.number ?? (op[2] ? 0 : FLOAT);
  if (type !== FLOAT) return null;

  const output = texts(2)[0];
  const own = (name: string) => `${NOISE_INPUT}/${count}/${name}`;
  // The list of integers is packed or not.
  const shape = (attributes.get("shape") ?? []).filter((f) => f.id === 8).flatMap((f) => (f.raw[0] % 8 === 0 ? [f.number] : [...unpack(f.body)]));
  const [scale, shift] =
    op[1] === "Normal"
      ? [floatOf("scale", 1), floatOf("mean", 0)]
      : [(floatOf("high", 1) - floatOf("low", 0)) / 2, (floatOf("high", 1) + floatOf("low", 0)) / 2];
  const spread = op[1] === "Normal" ? own("normal") : own("even");
  return concat([
    op[2] ? node("Shape", texts(1), own("shape")) : constant(own("shape"), BigInt64Array.from(shape, BigInt), [shape.length]),
    // The numbers from `start` on, and from the first one again when the noise ends.
    node("ReduceProd", [own("shape")], own("length"), [concat([text(1, "keepdims"), num(3, 0), num(20, 2)])]),
    integer(own("start"), count * NODE_STRIDE),
    integer(own("one"), 1),
    node("Add", [own("start"), own("length")], own("end")),
    node("Range", [own("start"), own("end"), own("one")], own("places")),
    node("Size", [NOISE_INPUT], own("size")),
    node("Mod", [own("places"), own("size")], own("indices")),
    node("Gather", [NOISE_INPUT, own("indices")], own("flat")),
    node("Reshape", [own("flat"), own("shape")], own("normal")),
    // The distribution function of a normal number is uniform: erf(x / sqrt(2)) lies evenly between -1 and 1.
    ...(op[1] === "Uniform"
      ? [float(own("half"), Math.SQRT1_2), node("Mul", [own("normal"), own("half")], own("narrow")), node("Erf", [own("narrow")], own("even"))]
      : []),
    float(own("scale"), scale),
    float(own("shift"), shift),
    node("Mul", [spread, own("scale")], own("scaled")),
    node("Add", [own("scaled"), own("shift")], output),
  ]);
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

/** The model with its random nodes replaced, or null if it has none, or is damaged. ONNX Runtime then says what is wrong. */
export function noiseAsInput(model: Uint8Array): Uint8Array | null {
  try {
    return replaceRandomNodes(model);
  } catch (e) {
    if (e instanceof Damaged) return null;
    throw e;
  }
}

function replaceRandomNodes(model: Uint8Array): Uint8Array | null {
  let count = 0;

  const changeNode = (body: Uint8Array): Uint8Array | null => {
    const replaced = withoutChance(body, count);
    if (replaced) {
      count++;
      return replaced;
    }
    // Attributes with the graphs of If and Loop: g is 6, graphs is 11.
    const changed = change(body, 5, (attribute) => {
      const inner = change(attribute, 6, (graph) => wrap(6, changeGraph(graph)));
      return wrap(5, change(inner ?? attribute, 11, (graph) => wrap(11, changeGraph(graph))) ?? inner);
    });
    return wrap(1, changed);
  };
  const changeGraph = (graph: Uint8Array) => change(graph, 1, changeNode);

  return change(model, 7, (graph) => {
    const changed = changeGraph(graph);
    if (!changed) return null;
    // ValueInfoProto: name 1, type 2. TypeProto: tensor_type 1. Tensor: elem_type 1, shape 2. Shape: dim 1. Dimension: dim_param 2.
    const shape = bytes(1, text(2, NOISE_INPUT));
    const type = bytes(1, concat([num(1, FLOAT), bytes(2, shape)]));
    return bytes(7, concat([changed, bytes(11, concat([text(1, NOISE_INPUT), bytes(2, type)]))]));
  });
}

const wrap = (id: number, body: Uint8Array | null) => body && bytes(id, body);

/** The message with some fields replaced by what `make` gives for their content, or null if it gives nothing for any. */
function change(message: Uint8Array, id: number, make: (body: Uint8Array) => Uint8Array | null): Uint8Array | null {
  let changed = false;
  const parts = readFields(message).map((field) => {
    const made = field.id === id ? make(field.body) : null;
    if (made) changed = true;
    return made ?? field.raw;
  });
  return changed ? concat(parts) : null;
}
