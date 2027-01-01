/** Checks archive/docs/guide.md, which people and AI read to write songs, against descriptor.json and the compiler of soraoto:
 *  - its tables have every parameter, state key and command, with the same ranges
 *  - its errors, buttons and kinds of files are the ones of the plugin
 *  - its examples are songs without mistakes, whose states the plugin accepts
 *  - the AI tools of the web player read all of it from dist/plugin.wasm, and choose files the way it tells */
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { catalogEntry } from "../../../soraoto_dsl/engine/compiler/catalog.ts";
import { compile } from "../../../soraoto_dsl/engine/compiler/index.ts";
import { syllables } from "../../../soraoto_dsl/engine/compiler/lyrics.ts";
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

// What a parameter needs to do something is known only to the code, so the list here is the one to keep right (docs/specs §4).
const NEEDS: Record<string, string> = {
  ...Object.fromEntries(["level", "steps", "language", "seed"].map((p) => [p, "すべて"])),
  ...Object.fromEntries(["gender", "velocity", "breathiness", "tension", "energy", "voicing", "depth", "pitch_steps", "variance_steps", "pitch_expr"].map((p) => [p, "音源による"])),
  tone_shift: "ボコーダによる",
  speaker_mix: "話者が 2 人以上",
};
assert.deepEqual(Object.fromEntries(table("名前").map((r) => [code(r[0]), r[3]])), NEEDS);

// Every name in code is one of the plugin or of the language.
const names = new Set([
  ...entry.parameters.flatMap((p) => [p.path, ...(p.values ?? [])]), ...entry.schema!.song.map((f) => f.path), ...entry.commands!.map((c) => c.id), ...entry.slots!.map((s) => s.id),
  ...["state", "slots", "language", "pitch_curve", "phoneme_offsets"], // soraotoDSL
  ...["speakers", "color"], // files of a voicebank
  ...["read_plugin_guide", "topic", "commands"], // tools of an AI
]);
for (const [, name] of guide.matchAll(/`([a-z]+(?:_[a-z]+)*)`/g)) assert(names.has(name), `${name} is not known`);

// Values to try are in the range of the parameter that they stand beside.
for (const [wish, change] of table("したいこと")) for (const p of entry.parameters) {
  if (change.includes(`\`${p.path}\``)) for (const [, v] of change.matchAll(/`(-?[\d.]+)`/g)) assert(Number(v) >= p.min && Number(v) <= p.max, `${wish}: ${v}`);
}

// Errors are in the code, apart from what stands for "…".
const sources = readdirSync(path.join(root, "renderer/src"), { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts")).map((f) => readFileSync(path.join(root, "renderer/src", f), "utf8")).join("\n");
const errors = table("症状かエラー").flatMap((r) => [...r[0].matchAll(/`([^`]+)`/g)].map((m) => m[1]));
assert(errors.length >= 6);
for (const e of errors) for (const part of e.split("…")) assert(sources.includes(part), `no error says ${part}`);

// Words in 「」 are on the screen, or in the guide itself.
const words = readFileSync(path.join(root, "archive/ui/main.soraotoui"), "utf8").split("    en {")[0];
const menus = readFileSync(path.join(root, "src/lib.rs"), "utf8");
const own = new Set(["は", "へ", "音源による", "ボコーダによる", "オートメーション", "できる"]);
for (const [, w] of guide.matchAll(/「([^」]+)」/g)) assert(own.has(w) || guide.includes(`\n## ${w}\n`) || words.includes(`: "${w}"`) || words.includes(`: "${w} (`) || menus.includes(`say("${w}", `), `「${w}」 is not on the screen`);

const kinds = (what: string) => [...guide.match(new RegExp(`${what}（([^）]*)）`))![1].matchAll(/`\.(\w+)`/g)].map((m) => m[1]);
assert.deepEqual([kinds("- 音源"), kinds("外部ボコーダ")], entry.slots!.map((s) => s.extensions));

const MODULE = `./Plugins/${d.id}.soraotoplug`;
const examples = [...guide.matchAll(/^```soraoto\n([^]*?)^```$/gm)].map((m) => m[1]);
assert(examples.length > 0);
for (const text of examples) {
  const { song, diagnostics } = compile(/^section/m.test(text) ? text : `${text}\nsection A 1 { }`, { catalog: {}, plugin: (uri) => (uri.endsWith(MODULE.slice(2)) ? entry : undefined) });
  assert.deepEqual(diagnostics, [], text);
  const sound = song.channels.find((c) => c.name === "Vocal")!.sound!;
  for (const key of Object.keys(sound.state ?? {})) assert(entry.schema!.song.some((f) => f.path === key) && typeof sound.state![key] === "string", key);
}
// The short pieces in the text, in a song of their own
const pieces = `import plugin DiffSinger from "${MODULE}"\ntrack Vocal { sound: DiffSinger  performance: vocal { language: "ja-JP" } }\nsection A 2 {\n  Vocal { @4 c4{ phoneme_offsets: [-30ms, 10ms] } d!0.8 e!0.5 f{ pitch_curve: curve { 0st -> 0.6st } } | c4 d e f | }\n  Vocal.lyrics { "今日{きょう} は{わ} へ{え} _ 今{きょ}{う} 你{ni} ら" }\n  Vocal.sound.breathiness { 0.0 -> 0.5 | ~ | }\n}`;
for (const piece of ["今日{きょう}", "は{わ}", "へ{え}", "今{きょ}{う}", "你{ni}", "!0.5", "{ pitch_curve: curve { 0st -> 0.6st } }", "{ phoneme_offsets: [-30ms, 10ms] }", "!0.8", "Vocal.sound.breathiness { 0.0 -> 0.5 | ~ | }"]) assert(guide.includes(piece) && pieces.includes(piece), piece);
assert.deepEqual(compile(pieces, { catalog: {}, plugin: () => entry }).diagnostics, []);
// How many notes the words take, and what is sung on each
for (const [words, sung] of Object.entries({ "今日{きょう}": ["きょう"], "今{きょ}{う}": ["きょ", "う"], "食{た}べる": ["た", "べ", "る"], "食べる{たべる}": ["食", "べ", "たべる"], "きゃっんー": ["きゃ", "っ", "ん", "ー"] })) {
  if (words !== "きゃっんー") assert(guide.includes(`\`${words}\``), words);
  assert.deepEqual(syllables(words, () => assert.fail(words)).map((s) => s.reading || s.surface), sung);
}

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
assert.match(song(), /vocoder: "vocoder\.onnx"/, "but not the vocoder");

// Another voicebank or vocoder, after the vocoder before is taken away
const forget = async () => {
  for (const old of [/[ \t]*vocoder: "[^"]*"\n?/, /[ \t]*vocoders \{[^}]*\}\n?/]) assert.equal((await use("edit_song", { edits: [{ old_text: song().match(old)![0], new_text: "" }] })).changed, true);
};
await forget();
assert.equal(await run("choose_vocoder", [["vocoders/vocoder.onnx"]]), false, "the voicebank has a vocoder");
assert.equal(await run("choose_voicebank", [["voicebanks/singer.zip"]]), true);
await put(1, "second.onnx", new Uint8Array(40).fill(9));
assert.equal(await run("choose_vocoder", [["vocoders/vocoder.onnx"]]), true);
await forget();
assert.equal(await run("choose_vocoder", [["vocoders/second.onnx"]]), true);
assert.match(song(), /vocoder: "second\.onnx"/);
console.log("PASS guide:", Buffer.byteLength(guide), "bytes in", pages, "answers,", examples.length, "examples");
