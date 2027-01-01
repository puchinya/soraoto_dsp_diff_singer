/** Checks the screen of dist/plugin.wasm with the code of the Host, without a browser:
 *  - `archive/ui/main.soraotoui` has no errors (`readScreen`), says everything in Japanese and English, and has every parameter
 *  - the instance for the screen reads compressed voicebanks within its stack, and draws and answers menus
 *  - the screen and the renderer say the same about the same voicebanks
 *  VOICEBANK_PATH names a real voicebank to look into as well. */
import assert from "node:assert/strict";
import { closeSync, fstatSync, openSync, readFileSync, readSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { catalogEntry } from "../../../soraoto_dsl/engine/compiler/catalog.ts";
import { Float, decode } from "../../../soraoto_dsl/engine/host/cbor.ts";
import { descriptorOf } from "../../../soraoto_dsl/engine/host/descriptor.ts";
import { EditorInstance, type FileOf, type UiOutput } from "../../../soraoto_dsl/engine/host/editor.ts";
import { profileOf } from "../../../soraoto_dsl/engine/ui/profile.ts";
import { type Part, readScreen } from "../../../soraoto_dsl/engine/ui/screen.ts";
import { wrongIn } from "../../../soraoto_dsl/web-player/src/core/plugin/drawing.ts";
import { loadVoicebank } from "../../renderer/src/voicebank.ts";
import { packZip } from "./mini-voicebank.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const module = new WebAssembly.Module(readFileSync(path.join(root, "dist/plugin.wasm")));
const entry = catalogEntry(descriptorOf(module), "diff-singer");

// The screen file
const { screen, diagnostics } = readScreen(readFileSync(path.join(root, "archive/ui/main.soraotoui"), "utf8"), profileOf(entry, new Set()));
assert.deepEqual(diagnostics, []);
const shown = new Set<string>();
const said: Record<string, string>[] = [];
const visit = (part: Part): void => {
  if (part.kind === "when") return [...part.then, ...part.else].forEach(visit);
  if (part.kind === "tabs") return part.pages.forEach((p) => (said.push(p.settings.title as Record<string, string>), p.children.forEach(visit)));
  part.targets.forEach((t) => shown.add(t));
  for (const key of ["label", "text"]) if (part.settings[key]) said.push(part.settings[key] as Record<string, string>);
  if (["knob", "number", "select"].includes(part.name)) assert(part.settings.label, `${part.targets} has no label`);
  part.children.forEach(visit);
};
screen!.parts.forEach(visit);
for (const words of said) assert(words.ja && words.en, JSON.stringify(words));
for (const p of entry.parameters) assert(shown.has(p.path), `${p.path} is not on the screen`);

// The instance behind it
const text = (s: string) => new TextEncoder().encode(s);
const COLORS = 64;
const config = `# ${"long comment ".repeat(300)}\nacoustic: acoustic.onnx\nvocoder: dsvocoder\nspeakers:\n${Array.from({ length: COLORS }, (_, i) => `- embeds/voice${i}\n`).join("")}`;
const character = `name: Test\nsubbanks:\n${Array.from({ length: COLORS }, (_, i) => `- {color: '${String(i).padStart(2, "0")}: 声${i}', prefix: '', suffix: embeds/voice${i}, tone_ranges: [C1-B7]}\n`).join("")}`;
const base = [
  { path: "Test/dsconfig.yaml", bytes: text(config) },
  { path: "Test/character.yaml", bytes: text(character) },
  { path: "Test/acoustic.onnx", bytes: new Uint8Array(9) },
];
const bodies: Record<string, Uint8Array> = {
  "full.zip": packZip([...base, { path: "Test/dsvocoder/vocoder.yaml", bytes: text("model: v.onnx\n") }, { path: "Test/dsvocoder/v.onnx", bytes: new Uint8Array(9) }], true),
  "bare.zip": packZip(base, true),
  "v.oudep": packZip([{ path: "vocoder.yaml", bytes: text("model: v.onnx\n") }, { path: "v.onnx", bytes: new Uint8Array(9) }], true),
};
const real = process.env.VOICEBANK_PATH ? openSync(process.env.VOICEBANK_PATH, "r") : null;
let most = 0;
const asset = (uri: string) => {
  const name = decodeURIComponent(uri.slice("asset://".length));
  if (name === "real.zip" && real !== null) {
    return { size: fstatSync(real).size, read: (offset: number, into: Uint8Array) => ((most += into.length), readSync(real, into, 0, into.length, offset)) };
  }
  const body = bodies[name];
  return body && { size: body.length, read: (offset: number, into: Uint8Array) => { const part = body.subarray(offset, offset + into.length); into.set(part); return part.length; } };
};
const file = (name: string, slot = "voicebanks"): FileOf => ({ name, slot, size: 100, uri: `asset://${name}` });
const start = (files: FileOf[] = [], song?: Uint8Array) => new EditorInstance(module, { sampleRate: 48000, params: {}, state: { ...(song && { song }) }, files }, { asset });
const open = (e: EditorInstance, language = "ja", width = 480) =>
  e.events([{ canvas: "status", kind: "open", time_ms: new Float(0), width: new Float(width), height: new Float(168), scale: new Float(1), language, theme: { accent: 1, background: 2, surface: 3, text: 4, dim: 5, line: 6 }, knob_mode: "linear" }]);
const choose = (e: EditorInstance, id: number | null) => e.events([{ canvas: null, kind: "menu", time_ms: new Float(0), id }]);
const labels = (out: UiOutput) => {
  const [drawing] = out.drawings;
  assert(drawing, "no drawing");
  assert.equal(wrongIn(drawing, () => false), null);
  return drawing.regions.map((r) => r.label);
};
const items = (out: UiOutput) => (out.actions.find((a) => a.kind === "show_menu") as unknown as { items: { id: number; label: string; checked: boolean; enabled: boolean }[] }).items;
const song = (e: EditorInstance) => decode(e.state("song"));

const e = start();
assert.match(labels(open(e)).at(-1)!, /音源が選ばれていません/);
let out = e.run("choose_voicebank", [[file("bare.zip")]]);
assert.deepEqual(out.actions, [{ kind: "state_changed", target: "song" }]);
assert.deepEqual(labels(out), ["音源: bare.zip", "話者: 音源の既定", "ブレンド話者: なし", "ボコーダ: なし", "歌い方の番号: 0（既定）", "この音源にはボコーダが入っていません。外部ボコーダを追加して選んでください。"]);
const speakers = items(e.run("choose_speaker", []));
assert.equal(speakers.length, COLORS + 1);
assert.deepEqual(speakers[COLORS], { id: COLORS, label: "63: 声63", checked: false, enabled: true });
assert.equal(labels(choose(e, 2))[1], "話者: 01: 声1");
assert.equal(labels(e.run("choose_vocoder", [[file("v.oudep", "vocoders")]])).at(-1), "必要なファイルがそろっています。");
assert.equal(labels(e.run("next_take", []))[4], "歌い方の番号: 1");
assert.deepEqual(song(e), { seed: 1, speaker: "embeds/voice1", vocoder: "v.oudep", voicebank: "bare.zip" });

// Another instance takes the files and the state of the song, as after an undo or in the next session.
const again = start([file("bare.zip"), file("v.oudep", "vocoders")], e.state("song"));
assert.deepEqual(labels(open(again, "en", 316)), ["Voicebank: bare.zip", "Speaker: 01: 声1", "Blend speaker: None", "Vocoder: v.oudep", "Take number: 1", "All needed files are here."]);
out = again.run("choose_voicebank", [[file("bare.zip"), file("full.zip")]]);
assert.deepEqual(items(out).map((i) => i.checked), [true, false]);
choose(again, 2);
assert.deepEqual(song(again), { seed: 1, vocoder: "v.oudep", voicebank: "full.zip" });
assert.equal(items(again.run("choose_vocoder", [[file("v.oudep", "vocoders")]]))[0].label, "(Vocoder in the voicebank)");
assert.equal(labels(choose(again, 0))[3], "Vocoder: In the voicebank");

// The rules of src/voicebank.rs and those of the renderer
type Files = Record<string, string>;
const PLAIN: Files = { "dsconfig.yaml": "", "acoustic.onnx": "x", "phonemes.txt": "SP\na\n", "vocoder.onnx": "x" };
const without = (...names: string[]) => Object.fromEntries(Object.entries(PLAIN).filter(([n]) => !names.includes(n)));
const bare = without("vocoder.onnx"), voiceless = without("acoustic.onnx"), net = { "net.onnx": "x" };
const cases: [what: string, files: Files][] = [
  ["plain", PLAIN],
  ["no vocoder", bare],
  ["a vocoder of OpenUtau that is not there", { ...bare, "dsconfig.yaml": "vocoder: nsf_hifigan\n" }],
  ["no acoustic model", voiceless],
  ["no dsconfig.yaml", without("dsconfig.yaml")],
  ["dsmain", { "dsmain/dsconfig.yaml": "speakers: [a]\n", "dsmain/acoustic.onnx": "x", "phonemes.txt": "a\n", "vocoder.onnx": "x" }],
  ["a value below its key", { ...voiceless, ...net, "dsconfig.yaml": "acoustic:\n  net.onnx\n" }],
  ["a folded value", { ...voiceless, ...net, "dsconfig.yaml": "acoustic: >-\n  net.onnx\nspeakers: [a]\n" }],
  ["a literal value", { ...voiceless, ...net, "dsconfig.yaml": "acoustic: |\n  net.onnx\n" }],
  ["a space at the end", { ...voiceless, ...net, "dsconfig.yaml": "acoustic: 'net.onnx '\n" }],
  ["letter case", { ...voiceless, "é.onnx": "x", "dsconfig.yaml": "acoustic: É.onnx\n" }],
  ["a folder", { ...bare, "nets/v.onnx": "x", "dsconfig.yaml": "vocoder:\n  nets\n" }],
  ["a folder with a space at the end", { ...bare, "nets/v.onnx": "x", "dsconfig.yaml": "vocoder: 'nets '\n" }],
  ["a model below its key", { ...bare, ...net, "vocoder.yaml": "model:\n  net.onnx\n" }],
  ["a vocoder.yaml without its model", { ...bare, "vocoder.yaml": "model: net.onnx\n" }],
  ["the first vocoder.yaml counts", { ...bare, "dsconfig.yaml": "", "dsvocoder/vocoder.yaml": "", "vocoder.yaml": "model: net.onnx\n" }],
  ["dsmain hides the other vocoder.yaml", { "dsmain/dsconfig.yaml": "", "dsmain/acoustic.onnx": "x", "phonemes.txt": "a\n", "dsmain/dsvocoder/vocoder.yaml": "", "dsvocoder/vocoder.yaml": "model: net.onnx\n", "dsvocoder/net.onnx": "x" }],
  ["a key twice", { ...PLAIN, "dsconfig.yaml": "speakers: [x]\nspeakers:\n- a\n- b\n" }],
  ["names below a dash", { ...PLAIN, "dsconfig.yaml": "speakers:\n-\n  a\n- b\n  c\n" }],
  ["characters beyond 16 bits", { ...PLAIN, "dsconfig.yaml": 'speakers: ["\\ud83d\\ude00", b.emb, 01, null]\n' }],
  ["a key inside a text", { ...PLAIN, "dsconfig.yaml": "note: 'one\n\nspeakers: [z]\n'\nspeakers: [a, b]\n" }],
  ["a key inside a block", { ...PLAIN, "dsconfig.yaml": "speakers: [a, b]\nnote: |\n  speakers: [z]\n" }],
  ["a list in brackets over lines", { ...PLAIN, "dsconfig.yaml": "speakers: [a, # one\n  'b c',\n]\n" }],
  ["a list in a list", { ...PLAIN, "dsconfig.yaml": "speakers:\n-\n  - x\n  - y\n- b\n" }],
  ["a tab after the dash", { ...PLAIN, "dsconfig.yaml": "speakers:\n-\ta\n-\tb\n" }],
  ["letter case of dsvocoder", { ...bare, ...{ "DSVocoder/vocoder.yaml": "", "DSVocoder/net.onnx": "x" } }],
  ["letter case of a folder with vocoder.yaml", { ...bare, "dsconfig.yaml": "vocoder: Nets\n", "nets/vocoder.yaml": "", "nets/n.onnx": "x" }],
  ["letter case of a folder without vocoder.yaml", { ...bare, "dsconfig.yaml": "vocoder: Nets\n", "nets/n.onnx": "x" }],
  ["letter case of dsmain", { "DSMAIN/dsconfig.yaml": "vocoder: v\n", "DSMAIN/acoustic.onnx": "x", "DSMAIN/v/n.onnx": "x", "phonemes.txt": "a\n" }],
];
const compare = async (what: string, name: string) => {
  const loaded = await loadVoicebank(new Blob([bodies[name] as Uint8Array<ArrayBuffer>])).then((vb) => ({ names: vb.speakers.acoustic?.names ?? [] }), (e: Error) => e.message);
  const s = start();
  open(s, "en");
  const notice = labels(s.run("choose_voicebank", [[file(name)]])).at(-1)!;
  const want = typeof loaded !== "string" ? /^All needed files/ : /No vocoder/.test(loaded) ? /no vocoder of its own/ : /dsconfig\.yaml was not/.test(loaded) ? /no dsconfig/ : /acoustic\.onnx was not/.test(loaded) ? /no acoustic/ : null;
  assert(want, `${what}: ${loaded}`);
  assert.match(notice, want, what);
  if (typeof loaded !== "string") assert.deepEqual(items(s.run("choose_speaker", [])).filter((i) => i.id > 0 && i.enabled).map((i) => i.label), loaded.names, what);
};
for (const [what, files] of cases) {
  const entries = Object.entries(files).map(([path, body]) => ({ path: `V/${path}`, bytes: text(body) }));
  for (const deflated of [true, false]) {
    bodies["case.zip"] = packZip(entries, deflated);
    await compare(what, "case.zip");
  }
}
bodies["case.zip"] = packZip([{ path: "V/dsconfig.yaml", bytes: text("acoustic: no.onnx\nspeakers: [z]\n") }, ...Object.entries({ ...voiceless, ...net, "dsconfig.yaml": "acoustic: net.onnx\nspeakers: [a]\n" }).map(([path, body]) => ({ path: `V/${path}`, bytes: text(body) }))]);
await compare("a file twice", "case.zip");
// A folder name and a comment from a computer with CP932
const own = { ...bare, "dsconfig.yaml": "vocoder: abcd\n", "abcd/n.onnx": "x" };
for (const files of [{ ...PLAIN, "dsconfig.yaml": "# abcd\nspeakers: [a, b]\n" }, own, { ...own, "abcd/vocoder.yaml": "" }]) {
  const cp932 = packZip(Object.entries(files).map(([path, body]) => ({ path: `abcd/${path}`, bytes: text(body) })));
  for (let at; (at = cp932.indexOf("abcd")) >= 0; ) cp932.set([0x89, 0xcc, 0x8e, 0xe8], at);
  bodies["case.zip"] = cp932;
  await compare("CP932", "case.zip");
}

if (real !== null) {
  const r = start();
  open(r);
  console.log(labels(r.run("choose_voicebank", [[file("real.zip")]])).join("\n"));
  console.log(items(r.run("choose_speaker", [])).map((i) => `${i.enabled ? "" : "（選べない）"}${i.label}`).join("\n"));
  console.log(`read ${most} bytes of ${fstatSync(real).size}`);
  closeSync(real);
}
console.log("PASS screen");
