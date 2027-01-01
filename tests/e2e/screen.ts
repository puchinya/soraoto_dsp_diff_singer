/** Checks the screen of dist/plugin.wasm with the code of the Host, without a browser:
 *  - `archive/ui/main.soraotoui` has no errors (`readScreen`), says everything in Japanese and English, and has every parameter
 *  - the instance for the screen reads compressed voicebanks within its stack, and draws and answers menus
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

if (real !== null) {
  const r = start();
  open(r);
  console.log(labels(r.run("choose_voicebank", [[file("real.zip")]])).join("\n"));
  console.log(items(r.run("choose_speaker", [])).map((i) => `${i.enabled ? "" : "（選べない）"}${i.label}`).join("\n"));
  console.log(`read ${most} bytes of ${fstatSync(real).size}`);
  closeSync(real);
}
console.log("PASS screen");
