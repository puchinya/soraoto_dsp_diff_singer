/** Checks archive/docs/guide.md, which people and AI read to write songs, against descriptor.json and the compiler of soraoto:
 *  - its tables have every parameter, state key and command, with the same ranges
 *  - its examples are songs without mistakes, whose states the plugin accepts
 *  - the AI tools of the web player read all of it from dist/plugin.wasm, and choose files the way it tells */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { catalogEntry } from "../../../soraoto_dsl/engine/compiler/catalog.ts";
import { compile } from "../../../soraoto_dsl/engine/compiler/index.ts";
import { descriptorOf } from "../../../soraoto_dsl/engine/host/descriptor.ts";
import { agentTools } from "../../../soraoto_dsl/web-player/src/core/agent.ts";
import { memoryDatabase } from "../../../soraoto_dsl/web-player/src/core/database.ts";
import { Library } from "../../../soraoto_dsl/web-player/src/core/library.ts";
import { AgentPlugins } from "../../../soraoto_dsl/web-player/src/core/plugin/agent.ts";
import { addToSlot, Bodies } from "../../../soraoto_dsl/web-player/src/core/plugin/bodies.ts";
import { homeOf } from "../../../soraoto_dsl/web-player/src/core/plugin/plugins.ts";
import { Session } from "../../../soraoto_dsl/web-player/src/core/session.ts";
import { songCompiler } from "../../../soraoto_dsl/web-player/src/core/song.ts";
import { Studio } from "../../../soraoto_dsl/web-player/src/core/studio.ts";
import { threads } from "../../../soraoto_dsl/web-player/tests/editor-thread.ts";
import { packZip } from "./mini-voicebank.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const guide = readFileSync(path.join(root, "archive/docs/guide.md"), "utf8");
const module = new WebAssembly.Module(readFileSync(path.join(root, "dist/plugin.wasm")));
const d = descriptorOf(module);
const entry = catalogEntry(d, "diff-singer");
assert(Buffer.byteLength(guide) <= 65536, "the guide is longer than 64 KiB (§70.12)");

/** The rows of the table whose first heading is `name`. */
const table = (name: string) => {
  const rows = guide.slice(guide.indexOf(`\n| ${name} |`) + 1).split("\n\n")[0].trim().split("\n");
  assert(rows[0].startsWith(`| ${name} |`), `there is no table ${name}`);
  return rows.slice(2).map((r) => r.split("|").slice(1, -1).map((c) => c.trim()));
};
const code = (text: string) => text.replaceAll("`", "");

assert.deepEqual(
  table("名前").map(([name, range, usual, , automation]) => [name, range, usual, automation].map(code)),
  entry.parameters.map((p) => [p.path, p.type === "enum" ? p.values!.join(" ") : `${p.min}〜${p.max}`, String(p.default), d.parameters.find((q) => q.path === p.path)!.automation === "none" ? "できない" : "できる"]),
);
assert.deepEqual(table("`state` のキー").map((r) => code(r[0])).sort(), entry.schema!.song.map((f) => f.path).sort());
assert.deepEqual(table("コマンド").map((r) => code(r[0])).sort(), entry.commands!.map((c) => c.id).sort());

// Every name in code that looks like one of the plugin is one.
const names = new Set([...entry.parameters.map((p) => p.path), ...entry.schema!.song.map((f) => f.path), ...entry.commands!.map((c) => c.id), "pitch_curve", "phoneme_offsets"]);
for (const [, name] of guide.matchAll(/`([a-z]+(?:_[a-z]+)+)`/g)) assert(names.has(name), `${name} is not known`);

const MODULE = `./Plugins/${d.id}.soraotoplug`;
const examples = [...guide.matchAll(/^```soraoto\n([^]*?)^```$/gm)].map((m) => m[1]);
assert(examples.length > 0);
for (const text of examples) {
  const { song, diagnostics } = compile(/^section/m.test(text) ? text : `${text}\nsection A 1 { }`, { catalog: {}, plugin: (uri) => (uri.endsWith(MODULE.slice(2)) ? entry : undefined) });
  assert.deepEqual(diagnostics, [], text);
  const sound = song.channels.find((c) => c.name === "Vocal")!.sound!;
  for (const key of Object.keys(sound.state ?? {})) assert(entry.schema!.song.some((f) => f.path === key), key);
}
// The short pieces in the text, in a song of their own
const pieces = `import plugin DiffSinger from "${MODULE}"\ntrack Vocal { sound: DiffSinger  performance: vocal { language: "ja-JP" } }\nsection A 2 {\n  Vocal { @4 c4{ phoneme_offsets: [-30ms, 10ms] } d!0.8 e f | c4:4 | }\n  Vocal.lyrics { "今日{きょう} は{わ} へ{え} _ ら" }\n  Vocal.sound.breathiness { 0.0 -> 0.5 | ~ | }\n}`;
for (const piece of ["今日{きょう}", "は{わ}", "へ{え}", "{ phoneme_offsets: [-30ms, 10ms] }", "!0.8", "Vocal.sound.breathiness { 0.0 -> 0.5 | ~ | }"]) assert(guide.includes(piece) && pieces.includes(piece), piece);
assert.deepEqual(compile(pieces, { catalog: {}, plugin: () => entry }).diagnostics, []);

// The AI tools, with the song of the guide open and files in the slots
const database = memoryDatabase(), library = new Library(database), bodies = new Bodies(database);
const compileSong = songCompiler({ catalog: {}, describe: async () => d });
const session: any = new Session({ compile: compileSong, module: (name: string) => studio.textOfModule(name), painted: async () => {}, frame: () => 0, cancelFrame() {} } as any);
const studio: any = new Studio(session, library, { read: async () => JSON.stringify({ songs: [] }) } as any);
await studio.start();
const plugins = new AgentPlugins({ session, shelf: () => bodies, catalog: async () => ({}), offers: async () => [], open: async () => ({ module, resources: new Map(), shared: false }), thread: threads().make });
const tools = agentTools({ studio, plugins, compile: compileSong, renders: { edited() {} } } as any);
const use = async (name: string, input: object): Promise<any> => {
  const out: any = await tools.find((t) => t.name === name)!.run(input as any);
  return out.content ? JSON.parse(out.content[0].text) : out;
};
const installed = { id: d.id, module: `songs/Plugins/${d.id}.soraotoplug` };
const put = (slot: number, name: string, body: Uint8Array) => addToSlot(bodies, homeOf(installed), entry.slots![slot] as any, name, new Blob([body as BlobPart]));
const bytes = (s: string) => new TextEncoder().encode(s);
const bank = (...files: string[]) => packZip([{ path: "B/dsconfig.yaml", bytes: bytes("acoustic: acoustic.onnx\nspeakers:\n- embeds/soft\n- embeds/power\n") }, { path: "B/acoustic.onnx", bytes: new Uint8Array(9) }, ...files.map((f) => ({ path: f, bytes: new Uint8Array(9) }))]);
await put(0, "singer.zip", bank());
await put(0, "other.zip", bank("B/dsvocoder/vocoder.onnx"));
await put(1, "vocoder.onnx", new Uint8Array(40).fill(8));
await studio.addSong(`title: "Guide"\n${examples[0]}`);

let read = "", pages = 0;
for (let from: number | undefined = 1; from; pages++) {
  const part: any = await use("read_plugin_guide", { name: "DiffSinger", from });
  assert(!part.error, part.error);
  read += `${read && "\n"}${part.text}`;
  from = part.next_from;
}
assert.equal(read, guide, "the tool does not give the whole guide (or dist/ is older than the guide, or a line is longer than 400 characters)");
assert.match(JSON.stringify(await use("read_plugin_guide", { name: "DiffSinger", topic: "commands" })), /voicebanks\/singer\.zip/);

const run = async (command: string, args: unknown[]) => {
  const out = await use("run_plugin_command", { place: "Vocal.sound", command, arguments: args });
  assert.equal(out.done, true, out.error);
  return out.changed_song;
};
const song = () => session.document.text as string;
assert(guide.includes('`[["voicebanks/singer.zip"]]`') && guide.includes('`[["vocoders/vocoder.onnx"]]`'));
assert.equal(await run("choose_voicebank", [["voicebanks/singer.zip", "voicebanks/other.zip"]]), false, "two files open a menu, which does nothing here");
assert.equal(await run("choose_voicebank", [["voicebanks/singer.zip"]]), true);
assert.match(song(), /voicebank: "singer\.zip"/);
assert.match(song(), /voicebanks \{\s*"singer\.zip": "sha256:[0-9a-f]{64}"/);
for (const c of ["choose_speaker", "choose_speaker_b"]) assert.equal(await run(c, []), false, `${c} opens a menu`);
assert.equal(await run("choose_vocoder", [["vocoders/vocoder.onnx"]]), true);
assert.match(song(), /vocoder: "vocoder\.onnx"/);
assert.equal(await run("choose_vocoder", [["vocoders/vocoder.onnx"]]), false, "a vocoder is chosen already");
assert.equal((await use("edit_song", { edits: [{ old_text: 'voicebank: "singer.zip"', new_text: 'voicebank: "singer.zip"\n      speaker: "embeds/soft"' }] })).changed, true);
assert.equal(await run("choose_voicebank", [["voicebanks/other.zip"]]), true);
assert(/voicebank: "other\.zip"/.test(song()) && !/speaker:/.test(song()), "another voicebank takes the speaker away");
console.log("PASS guide:", Buffer.byteLength(guide), "bytes in", pages, "answers,", examples.length, "examples");
