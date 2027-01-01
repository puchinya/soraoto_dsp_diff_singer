/** Renders the scores with OpenUtau and with this renderer, and compares them. See docs/design/openutau-compatibility.md.
 *
 *  OPENUTAU_SOURCE=<checkout of OpenUtau> VOICEBANK_PATH=<voicebank.zip> node tests/openutau/run.ts [score ...]
 *
 *  Needs macOS and the .NET SDK, whose packages come from nuget.org. The document lists what the voicebank must have.
 *  Copies of its models and all sounds stay in build/openutau, which is not in the repository. */
import { execFile, execFileSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import { makeNoise, NOISE_INPUT, NOISE_LENGTH, noiseAsInput } from "../../renderer/src/onnx-noise.ts";
import { compare } from "./compare.ts";

/** The differences that are allowed with the same noise: the mean, 95 % of them, and the largest one, which shows faults of
 *  a single place. They lie a little above what the scores give. The start of a phoneme may differ by less than a tick. */
const LIMITS = {
  startMs: [0.2, 0.5, 0.6],
  pitchCents: [2.4, 8, 40],
  breathinessDb: [0.2, 0.6, 4],
  tension: [0.03, 0.1, 0.6],
  levelDb: [0.25, 1.3, 4.5],
  melDb: [1.1, 3.6, 30],
};

const here = import.meta.dirname;
const work = path.resolve(here, "../../build/openutau");
const { OPENUTAU_SOURCE: source, VOICEBANK_PATH: voicebank } = process.env;
if (!source || !voicebank) throw new Error("Set OPENUTAU_SOURCE and VOICEBANK_PATH.");
if (process.platform !== "darwin") throw new Error("This runs only on macOS: OpenUtau keeps its files elsewhere on other systems, and the browser is started for Metal.");
const run = promisify(execFile);
const env = { ...process.env, OPENUTAU_SOURCE: path.resolve(source), DOTNET_CLI_TELEMETRY_OPTOUT: "1" };

const varint = (v: number) => {
  const out: number[] = [];
  for (; v > 127; v = Math.floor(v / 128)) out.push((v % 128) | 128);
  return Buffer.from([...out, v]);
};
const field = (id: number, body: Buffer) => Buffer.concat([varint(id * 8 + 2), varint(body.length), body]);

/** Both programs get the same noise, as a value in the models. Otherwise every rendering of OpenUtau is another one. */
function prepareVoicebank() {
  rmSync(work, { recursive: true, force: true });
  const singers = path.join(work, "singers");
  mkdirSync(singers, { recursive: true });
  execFileSync("unzip", ["-q", path.resolve(voicebank!), "-d", singers]);
  const noise = Buffer.from(makeNoise(1).buffer);
  // TensorProto: dims 1, data_type 2 (float is 1), name 8, raw_data 9. As initializer (5) of the graph (7) it is the default of the input.
  const tensor = Buffer.concat([varint(8), varint(NOISE_LENGTH), varint(16), varint(1), field(8, Buffer.from(NOISE_INPUT)), field(9, noise)]);
  for (const file of readdirSync(singers, { recursive: true }) as string[]) {
    const full = path.join(singers, file);
    if (!file.endsWith(".onnx")) continue;
    const { model, left } = noiseAsInput(readFileSync(full));
    if (left.length > 0) throw new Error(`${file} makes noise that cannot be fixed: ${left.join(", ")}`);
    // A message may come in two parts, which are merged.
    if (model) writeFileSync(full, Buffer.concat([model, field(7, field(5, tensor))]));
  }
  execFileSync("zip", ["-q", "-0", "-r", path.join(work, "voicebank.zip"), "."], { cwd: singers });
  return singers;
}

const names = process.argv.length > 2 ? process.argv.slice(2) : readdirSync(path.join(here, "scores")).map((f) => path.basename(f, ".json"));
const singers = prepareVoicebank();
await run("dotnet", ["build", here, "-c", "Release", "-v", "q", "-o", path.join(work, "bin")], { env });

const score = (name: string) => path.join(here, "scores", `${name}.json`);
const out = (name: string, program: string) => path.join(work, `${name}.${program}`);
// OpenUtau runs on the CPU. Two at a time leave some of it free.
const waiting = [...names];
const openUtau = async () => {
  for (let name = waiting.shift(); name; name = waiting.shift()) {
    // A home folder for each, as OpenUtau keeps settings and results there.
    const home = path.join(work, "home", name);
    mkdirSync(path.join(home, "Library/OpenUtau"), { recursive: true });
    await run("dotnet", [path.join(work, "bin/OpenUtau.Test.dll"), singers, score(name), out(name, "openutau")], { env: { ...env, HOME: home } });
  }
};
await Promise.all([openUtau(), openUtau()]);

let failed = false;
for (const name of names) {
  await run("node", [path.join(here, "soraoto-render.ts"), path.join(work, "voicebank.zip"), score(name), out(name, "soraoto")]);
  const result = compare(out(name, "openutau"), out(name, "soraoto.0"));
  console.log(`\n${name}`);
  for (const [what, limits] of Object.entries(LIMITS)) {
    const { mean, p95, max, bias } = result[what as keyof typeof result];
    const ok = [mean, p95, max].every((value, i) => value <= limits[i]);
    failed ||= !ok;
    console.log(`  ${ok ? "PASS" : "FAIL"} ${what.padEnd(14)} mean ${mean}, 95% ${p95}, largest ${max} (limits ${limits.join(", ")}), bias ${bias}`);
  }
}
if (failed) process.exitCode = 1;
