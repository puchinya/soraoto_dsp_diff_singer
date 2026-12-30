/** Inspects a real OpenUtau DiffSinger voicebank (.zip/.ouvb) and vocoder (.oudep/.zip/.onnx),
 *  printing every ZIP entry, YAML config, and every ONNX graph's input/output names, dtypes, and shapes. */
import { readFile } from "node:fs/promises";
import { ZipArchive } from "../renderer/src/zip.ts";

const ELEM_TYPE: Record<number, string> = {
  1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
  7: "int64", 8: "string", 9: "bool", 10: "float16", 11: "float64", 12: "uint32", 13: "uint64",
};

function readVarint(buf: Uint8Array, pos: number): [bigint, number] {
  let val = 0n, shift = 0n;
  while (pos < buf.length) {
    const b = buf[pos++];
    val |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [val, pos];
    shift += 7n;
  }
  return [val, pos];
}

function skipField(buf: Uint8Array, pos: number, wire: number): number {
  if (wire === 0) return readVarint(buf, pos)[1];
  if (wire === 1) return pos + 8;
  if (wire === 2) { const [len, next] = readVarint(buf, pos); return next + Number(len); }
  if (wire === 5) return pos + 4;
  throw new Error(`Unknown protobuf wire type ${wire}`);
}

function parseValueInfo(buf: Uint8Array): { name: string; dtype: string; shape: (number | string)[] } {
  let pos = 0, name = "", dtype = "?", shape: (number | string)[] = [];
  const dec = new TextDecoder();
  while (pos < buf.length) {
    const [tag, p1] = readVarint(buf, pos); pos = p1;
    const field = Number(tag >> 3n), wire = Number(tag & 7n);
    if (field === 1 && wire === 2) {
      const [len, p2] = readVarint(buf, pos);
      name = dec.decode(buf.subarray(p2, p2 + Number(len)));
      pos = p2 + Number(len);
    } else if (field === 2 && wire === 2) {
      const [len, p2] = readVarint(buf, pos);
      const typeProto = buf.subarray(p2, p2 + Number(len));
      pos = p2 + Number(len);
      // TypeProto field 1 = Tensor
      let tp = 0;
      while (tp < typeProto.length) {
        const [t2, q1] = readVarint(typeProto, tp); tp = q1;
        const f2 = Number(t2 >> 3n), w2 = Number(t2 & 7n);
        if (f2 === 1 && w2 === 2) {
          const [l2, q2] = readVarint(typeProto, tp);
          const tensor = typeProto.subarray(q2, q2 + Number(l2));
          tp = q2 + Number(l2);
          let xp = 0;
          while (xp < tensor.length) {
            const [t3, r1] = readVarint(tensor, xp); xp = r1;
            const f3 = Number(t3 >> 3n), w3 = Number(t3 & 7n);
            if (f3 === 1 && w3 === 0) {
              const [et, r2] = readVarint(tensor, xp); xp = r2;
              dtype = ELEM_TYPE[Number(et)] ?? `type(${et})`;
            } else if (f3 === 2 && w3 === 2) {
              const [l3, r2] = readVarint(tensor, xp);
              const sh = tensor.subarray(r2, r2 + Number(l3));
              xp = r2 + Number(l3);
              let sp = 0;
              while (sp < sh.length) {
                const [t4, s1] = readVarint(sh, sp); sp = s1;
                const f4 = Number(t4 >> 3n), w4 = Number(t4 & 7n);
                if (f4 === 1 && w4 === 2) {
                  const [l4, s2] = readVarint(sh, sp);
                  const dim = sh.subarray(s2, s2 + Number(l4));
                  sp = s2 + Number(l4);
                  let dp = 0, pushed = false;
                  while (dp < dim.length) {
                    const [t5, u1] = readVarint(dim, dp); dp = u1;
                    const f5 = Number(t5 >> 3n), w5 = Number(t5 & 7n);
                    if (f5 === 1 && w5 === 0) { const [dv, u2] = readVarint(dim, dp); dp = u2; shape.push(Number(dv)); pushed = true; }
                    else if (f5 === 2 && w5 === 2) { const [dl, u2] = readVarint(dim, dp); shape.push(dec.decode(dim.subarray(u2, u2 + Number(dl)))); dp = u2 + Number(dl); pushed = true; }
                    else dp = skipField(dim, dp, w5);
                  }
                  if (!pushed) shape.push("?");
                } else sp = skipField(sh, sp, w4);
              }
            } else xp = skipField(tensor, xp, w3);
          }
        } else tp = skipField(typeProto, tp, w2);
      }
    } else pos = skipField(buf, pos, wire);
  }
  return { name, dtype, shape };
}

function inspectOnnx(buf: Uint8Array) {
  let pos = 0;
  const inputs: ReturnType<typeof parseValueInfo>[] = [];
  const outputs: ReturnType<typeof parseValueInfo>[] = [];
  const initializers = new Set<string>();
  const ops = new Set<string>();
  const dec = new TextDecoder();
  let irVersion = 0, opset = 0;

  while (pos < buf.length) {
    const [tag, p1] = readVarint(buf, pos); pos = p1;
    const field = Number(tag >> 3n), wire = Number(tag & 7n);
    if (field === 1 && wire === 0) { const [v, p2] = readVarint(buf, pos); pos = p2; irVersion = Number(v); }
    else if (field === 7 && wire === 2) {
      const [len, p2] = readVarint(buf, pos);
      const graph = buf.subarray(p2, p2 + Number(len));
      pos = p2 + Number(len);
      let gp = 0;
      while (gp < graph.length) {
        const [gt, q1] = readVarint(graph, gp); gp = q1;
        const gf = Number(gt >> 3n), gw = Number(gt & 7n);
        if (gf === 1 && gw === 2) {
          // NodeProto: field 4 = op_type
          const [nl, q2] = readVarint(graph, gp);
          const node = graph.subarray(q2, q2 + Number(nl));
          gp = q2 + Number(nl);
          let np = 0;
          while (np < node.length) {
            const [nt, r1] = readVarint(node, np); np = r1;
            const nf = Number(nt >> 3n), nw = Number(nt & 7n);
            if (nf === 4 && nw === 2) { const [ol, r2] = readVarint(node, np); ops.add(dec.decode(node.subarray(r2, r2 + Number(ol)))); np = r2 + Number(ol); }
            else np = skipField(node, np, nw);
          }
        } else if (gf === 5 && gw === 2) {
          // Initializer TensorProto: field 8 = name
          const [il, q2] = readVarint(graph, gp);
          const init = graph.subarray(q2, q2 + Number(il));
          gp = q2 + Number(il);
          let ip = 0;
          while (ip < init.length) {
            const [it, r1] = readVarint(init, ip); ip = r1;
            const inf = Number(it >> 3n), inw = Number(it & 7n);
            if (inf === 8 && inw === 2) { const [nl, r2] = readVarint(init, ip); initializers.add(dec.decode(init.subarray(r2, r2 + Number(nl)))); ip = r2 + Number(nl); }
            else ip = skipField(init, ip, inw);
          }
        } else if (gf === 11 && gw === 2) {
          const [vl, q2] = readVarint(graph, gp);
          inputs.push(parseValueInfo(graph.subarray(q2, q2 + Number(vl))));
          gp = q2 + Number(vl);
        } else if (gf === 12 && gw === 2) {
          const [vl, q2] = readVarint(graph, gp);
          outputs.push(parseValueInfo(graph.subarray(q2, q2 + Number(vl))));
          gp = q2 + Number(vl);
        } else gp = skipField(graph, gp, gw);
      }
    } else if (field === 8 && wire === 2) {
      const [len, p2] = readVarint(buf, pos);
      const op = buf.subarray(p2, p2 + Number(len));
      pos = p2 + Number(len);
      let opPos = 0;
      while (opPos < op.length) {
        const [ot, q1] = readVarint(op, opPos); opPos = q1;
        const of = Number(ot >> 3n), ow = Number(ot & 7n);
        if (of === 2 && ow === 0) { const [v, q2] = readVarint(op, opPos); opPos = q2; opset = Math.max(opset, Number(v)); }
        else opPos = skipField(op, opPos, ow);
      }
    } else pos = skipField(buf, pos, wire);
  }
  return {
    irVersion,
    opset,
    inputs: inputs.filter((i) => !initializers.has(i.name)),
    outputs,
    randomOps: [...ops].filter((o) => /random|loop/i.test(o)),
  };
}

for (const file of process.argv.slice(2)) {
  console.log(`\n==================== ${file} ====================`);
  const bytes = await readFile(file);
  const zip = await ZipArchive.open(new Blob([bytes]));
  for (const e of zip.list()) {
    console.log(`  ${e.path} (${(e.size / 1048576).toFixed(2)} MB, method=${e.method})`);
  }
  for (const e of zip.list()) {
    if (/\.(yaml|yml|txt)$/i.test(e.path) && e.size < 32768 && !/dict|phoneme/i.test(e.path)) {
      console.log(`\n--- ${e.path} ---`);
      console.log((await zip.readText(e.path)).trim());
    }
    if (e.path.toLowerCase().endsWith(".onnx")) {
      console.log(`\n--- ONNX: ${e.path} ---`);
      const info = inspectOnnx(await zip.readBytes(e.path));
      console.log(`  ir=${info.irVersion} opset=${info.opset} random/loop=${JSON.stringify(info.randomOps)}`);
      console.log("  inputs:");
      for (const i of info.inputs) console.log(`    ${i.name}: ${i.dtype} [${i.shape.join(", ")}]`);
      console.log("  outputs:");
      for (const o of info.outputs) console.log(`    ${o.name}: ${o.dtype} [${o.shape.join(", ")}]`);
    }
  }
}
