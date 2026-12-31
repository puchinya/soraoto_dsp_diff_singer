import { describe, expect, it } from "vitest";
import { deflateRawSync } from "node:zlib";
import { buildPhraseSequence, preparePhraseLanguages } from "./phonemizer/index.ts";
import { katakanaToHiragana, phonemizeJapaneseSyllable } from "./phonemizer/ja.ts";
import { buildBasePitchMidi, resamplePaddedCurve, sampleParamFrames, scaleOpenUtauGender } from "./pipeline/curves.ts";
import { legacySpeedupForSteps, synthesizePhrase, type VoicebankSessions } from "./pipeline/synth.ts";
import { defaultTokenDurations, resolveTiming } from "./pipeline/timing.ts";
import { resampleAudio } from "./resample.ts";
import { DeterministicRng, hashSeed } from "./rng.ts";
import { EXPRESSION_PITCH, PARAM, type RenderNote } from "./types.ts";
import { speakerEmbeddingLane } from "./pipeline/speakers.ts";
import { defaultSpeaker, encodeTokens, loadVoicebank, speakerIndex, symbolKind } from "./voicebank.ts";
import { requireWebGpu, type WebGpuRuntime } from "./webgpu.ts";
import { parseYaml } from "./yaml.ts";
import { ZipArchive } from "./zip.ts";

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let i = 0; i < 8; i++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
  return n;
});
function crc32(bytes: Uint8Array): number {
  let c = ~0;
  for (const b of bytes) c = (c >>> 8) ^ CRC_TABLE[(c ^ b) & 255];
  return ~c >>> 0;
}

function makeZip(entries: { path: string; body: string | Uint8Array; compress?: boolean }[]): Blob {
  const parts: Uint8Array<ArrayBuffer>[] = [];
  const cd: Uint8Array<ArrayBuffer>[] = [];
  const u16 = (...v: number[]) => v.flatMap((n) => [n & 255, n >>> 8]);
  const u32 = (...v: number[]) => v.flatMap((n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, n >>> 24]);
  let offset = 0;
  for (const e of entries) {
    const raw = typeof e.body === "string" ? new TextEncoder().encode(e.body) : e.body;
    const packed = e.compress ? new Uint8Array(deflateRawSync(raw)) : new Uint8Array(raw);
    const method = e.compress ? 8 : 0;
    const name = new TextEncoder().encode(e.path);
    const head = [...u16(20, 0x800, method, 0, 0x21), ...u32(crc32(raw), packed.length, raw.length), ...u16(name.length, 0)];
    parts.push(Uint8Array.from([...u32(0x04034b50), ...head]), name, packed);
    cd.push(Uint8Array.from([...u32(0x02014b50), ...u16(20), ...head, ...u16(0, 0, 0), ...u32(0, offset)]), name);
    offset += 30 + name.length + packed.length;
  }
  const cdSize = cd.reduce((n, b) => n + b.length, 0);
  const eocd = Uint8Array.from([...u32(0x06054b50), ...u16(0, 0, entries.length, entries.length), ...u32(cdSize, offset), ...u16(0)]);
  return new Blob([...parts, ...cd, eocd], { type: "application/zip" });
}

describe("yaml & zip & voicebank", () => {
  it("parses OpenUtau dsconfig and dsdict YAML", () => {
    const cfg = parseYaml(`
sample_rate: 44100
hop_size: 512
use_breathiness_embed: true
speakers:
  - normal
  - whisper
entries:
  - grapheme: さ
    phonemes: [s, a]
`) as Record<string, unknown>;
    expect(cfg.sample_rate).toBe(44100);
    // Values of several lines, as a YAML library reads them. The keys after them must not get lost.
    const long = "a: |\n  x: 1\n  - y\nb: >-\n  p\n  q\nc: one\n  two\nd: [1,\n  {k: [2,\n 3]}\n]\ne: 'it''s\n  long'\nf:\n  [4]\ng:\n  five\nlist:\n- text: |\n    z\n  color: red\n- six\n  seven\nlast: 8\n";
    expect(parseYaml(long)).toEqual({
      a: "x: 1\n- y", b: "p q", c: "one two", d: [1, { k: [2, 3] }], e: "it's long", f: [4], g: "five",
      list: [{ text: "z", color: "red" }, "six seven"], last: 8,
    });
    expect(parseYaml("subbanks:\n- color:\n  suffix: normal\n- color:\n    x: 1\n  suffix:\n  - 2\n")).toEqual({
      subbanks: [{ color: null, suffix: "normal" }, { color: { x: 1 }, suffix: [2] }],
    });
    expect(parseYaml("- {grapheme: 'it''s, ok', phonemes: [a]}\n- 'Rock''n #1: x'")).toEqual([{ grapheme: "it's, ok", phonemes: ["a"] }, "Rock'n #1: x"]);
    expect(parseYaml("- {grapheme: don't, phonemes: [d, 'n']} # it's a word\n- don't: x")).toEqual([{ grapheme: "don't", phonemes: ["d", "n"] }, { "don't": "x" }]);
    expect(cfg.use_breathiness_embed).toBe(true);
    expect(cfg.speakers).toEqual(["normal", "whisper"]);
    expect(cfg.entries).toEqual([{ grapheme: "さ", phonemes: ["s", "a"] }]);
  });

  it("opens stored and deflated ZIP archives and loads voicebank metadata", async () => {
    const blob = makeZip([
      { path: "MySinger/character.yaml", body: "name: Sora\n", compress: true },
      {
        path: "MySinger/dsconfig.yaml",
        body: "sample_rate: 44100\nhop_size: 512\nnum_mel_bins: 128\nacoustic: acoustic.onnx\nspeakers: [normal, soft]\n",
        compress: true,
      },
      { path: "MySinger/acoustic.onnx", body: new Uint8Array([1, 2, 3]) },
      { path: "MySinger/dsvocoder/vocoder.onnx", body: new Uint8Array([4, 5, 6]) },
      { path: "MySinger/phonemes.txt", body: "SP\nAP\na\ni\nu\ne\no\ns\nk\nsh\nN\ncl\n", compress: true },
      { path: "MySinger/dsdict-ja.yaml", body: "entries:\n  - grapheme: さ\n    phonemes: [s, a]\n", compress: true },
    ]);

    const zip = await ZipArchive.open(blob);
    expect(zip.has("dsconfig.yaml")).toBe(true);

    const vb = await loadVoicebank(blob);
    expect(vb.config.name).toBe("Sora");
    expect(vb.config.speakers).toEqual(["normal", "soft"]);
    expect(vb.config.acousticPath).toBe("acoustic.onnx");
    expect(vb.config.vocoderPath).toBe("dsvocoder/vocoder.onnx");
    expect(vb.dictionariesByLang.get("ja")!.entries.get("さ")).toEqual(["s", "a"]);
  });

  it("fails with an explicit error when no vocoder is bundled or provided", async () => {
    const blob = makeZip([
      { path: "dsconfig.yaml", body: "acoustic: acoustic.onnx\n" },
      { path: "acoustic.onnx", body: new Uint8Array([1]) },
    ]);
    await expect(loadVoicebank(blob)).rejects.toThrow(/No vocoder found/i);
  });
});

describe("Japanese phonemizer & timing", () => {
  const vocab = new Map(["SP", "AP", "a", "i", "u", "e", "o", "s", "k", "sh", "t", "n", "N", "cl"].map((p, i) => [p, i]));
  const dict = new Map<string, string[]>([["さ", ["s", "a"]], ["き", ["k", "i"]]]);

  it("converts katakana, hiragana, romaji, and special tokens", () => {
    expect(katakanaToHiragana("サクラ")).toBe("さくら");
    expect(phonemizeJapaneseSyllable("サ", "a", dict, vocab)).toEqual(["s", "a"]);
    expect(phonemizeJapaneseSyllable("し", "a", dict, vocab)).toEqual(["sh", "i"]);
    expect(phonemizeJapaneseSyllable("ん", "a", dict, vocab)).toEqual(["N"]);
    expect(phonemizeJapaneseSyllable("ー", "i", dict, vocab)).toEqual(["i"]);
  });

  it("preserves §31.16 phoneme timing invariants with phoneme_offsets", async () => {
    const blob = makeZip([
      { path: "dsconfig.yaml", body: "acoustic: acoustic.onnx\n" },
      { path: "acoustic.onnx", body: new Uint8Array([1]) },
      { path: "vocoder.onnx", body: new Uint8Array([1]) },
      { path: "phonemes.txt", body: "SP\nAP\na\ni\nu\ne\no\ns\nk\n" },
    ]);
    const vb = await loadVoicebank(blob);
    const sr = 48000;
    const notes: RenderNote[] = [
      {
        start: 0,
        end: 24000,
        pitch: 60,
        velocity: 0.8,
        lyric: { surface: "さ", reading: "さ", language: "ja-JP", index: 0, count: 2, word_after: false, phrase_start: true, phrase_end: false },
        phonemes: [{ index: 0, offset: -1440 }, { index: 1, offset: 480 }],
        curves: [],
      },
      {
        start: 24000,
        end: 48000,
        pitch: 62,
        velocity: 0.8,
        lyric: { surface: "さ", reading: "さ", language: "ja-JP", index: 1, count: 2, word_after: true, phrase_start: false, phrase_end: true },
        phonemes: [],
        curves: [],
      },
    ];
    const seq = buildPhraseSequence(notes, sr, vb.config.frameHz, vb);
    // Second note is melisma -> vowel only ["a"]
    expect(seq.notePhonemes[0].phonemes).toEqual(["s", "a"]);
    expect(seq.notePhonemes[1].phonemes).toEqual(["a"]);

    const durs = defaultTokenDurations(seq, 1.0);
    const resolved = resolveTiming(notes, seq, durs, sr, vb.config.frameHz, 48000);

    expect(resolved.leadSamples).toBeGreaterThan(0);
    expect(resolved.phonemes.length).toBe(3);
    // Check soraoto_dsl phonemesOf invariants
    const [sPh, a1Ph, a2Ph] = resolved.phonemes;
    expect(sPh.start).toBeLessThan(sPh.base_start); // negative offset moved 's' earlier
    expect(a1Ph.start).toBeGreaterThan(a1Ph.base_start); // positive offset moved 'a' later
    expect(sPh.end).toBe(a1Ph.start); // adjacent boundary moved together
    expect(sPh.start).toBeGreaterThanOrEqual(-resolved.leadSamples);
    expect(a1Ph.end).toBeLessThanOrEqual(a2Ph.start);
    expect(a2Ph.end).toBeGreaterThan(a2Ph.start);
  });

  it("prunes collapsed inter-note SP on gated notes and keeps zero cumulative frame drift", async () => {
    const blob = makeZip([
      { path: "dsconfig.yaml", body: "acoustic: acoustic.onnx\n" },
      { path: "acoustic.onnx", body: new Uint8Array([1]) },
      { path: "vocoder.onnx", body: new Uint8Array([1]) },
      { path: "phonemes.txt", body: "SP\nAP\na\ni\nu\ne\no\ns\nk\nr\n" },
    ]);
    const vb = await loadVoicebank(blob);
    const sr = 48000;
    const frameHz = vb.config.frameHz;

    // 1. Gated notes (50 ms gap between notes) with consonant-initial syllables ("さ" "く" "ら"):
    //    Next consonant (~65 ms) overlaps previous vowel -> NO internal SP should be emitted.
    const lyrics = ["さ", "く", "ら"];
    const gated: RenderNote[] = lyrics.map((ch, i) => ({
      start: i * 24000,
      end: i * 24000 + 21600, // 0.45s note + 0.05s gap (gate 0.9)
      pitch: 60 + i * 2,
      velocity: 0.8,
      lyric: { surface: ch, reading: ch, language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: i === 0, phrase_end: i === 2 },
      phonemes: [],
      curves: [],
    }));
    const seq = buildPhraseSequence(gated, sr, frameHz, vb);
    // buildPhraseSequence omits trailing SP (OpenUtau dsdur format) and inserts SPs for 50 ms gaps (leading + 2 gaps = 3)
    expect(seq.tokens.filter((t) => t === "SP").length).toBe(3);
    const durs = defaultTokenDurations(seq, 1.0);
    const resolved = resolveTiming(gated, seq, durs, sr, frameHz, 3 * 24000);
    // ...but resolveTiming prunes collapsed internal SPs, leaving only leading & trailing SP,
    // and groups wordDiv in OpenUtau PaddedWordDivAndDur order ([SP,s], [a,k], [u,r], [a], [SP])!
    expect(resolved.tokens).toEqual(["SP", "s", "a", "k", "u", "r", "a", "SP"]);
    expect(resolved.wordDiv).toEqual(BigInt64Array.from([2n, 2n, 2n, 1n, 1n]));
    expect(resolved.wordDurFrames.reduce((a, b) => a + b, 0n)).toBe(BigInt(resolved.totalFrames));
    expect(resolved.noteDurFrames.reduce((a, b) => a + b, 0n)).toBe(BigInt(resolved.totalFrames));

    // Contiguous OpenUtau dsdur grouping check ([SP,s], [a,k], [u,r], [a]) + pitch PaddedNoteTimeline alignment
    const legato: RenderNote[] = lyrics.map((ch, i) => ({
      start: i * 19200,
      end: (i + 1) * 19200,
      pitch: 60 + i * 2,
      velocity: 0.85,
      lyric: { surface: ch, reading: ch, language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: i === 0, phrase_end: i === 2 },
      phonemes: [],
      curves: [],
    }));
    const legSeq = buildPhraseSequence(legato, sr, frameHz, vb);
    expect(legSeq.tokens).toEqual(["SP", "s", "a", "k", "u", "r", "a"]);
    expect(legSeq.wordDiv).toEqual(BigInt64Array.from([2n, 2n, 2n, 1n]));
    expect(legSeq.phMidi).toEqual(BigInt64Array.from([60n, 60n, 60n, 60n, 62n, 62n, 64n]));
    const legRes = resolveTiming(legato, legSeq, defaultTokenDurations(legSeq, 1.0), sr, frameHz, 3 * 19200);
    // PaddedNoteTimeline: head rest (ends at note 0 start = 0s, covering SP + 's'), 3 notes, tail rest
    expect(Array.from(legRes.noteRest)).toEqual([1, 0, 0, 0, 1]);
    expect(Array.from(legRes.noteMidi)).toEqual([60, 60, 62, 64, 64]);
    expect(legRes.noteDurFrames.reduce((a, b) => a + b, 0n)).toBe(BigInt(legRes.totalFrames));
    const headEndSec = legRes.originSec + Number(legRes.noteDurFrames[0]) / frameHz;
    expect(Math.abs(headEndSec - 0)).toBeLessThanOrEqual(1 / frameHz);

    // 2. Genuine 120 ms rest between vowel-only notes ("あ" -> "い") preserves a single internal SP.
    const restNotes: RenderNote[] = [
      { start: 0, end: 18000, pitch: 60, velocity: 0.8, lyric: { surface: "あ", reading: "あ", language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: true, phrase_end: false }, phonemes: [], curves: [] },
      { start: 23760, end: 42000, pitch: 62, velocity: 0.8, lyric: { surface: "い", reading: "い", language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: false, phrase_end: true }, phonemes: [], curves: [] },
    ];
    const rSeq = buildPhraseSequence(restNotes, sr, frameHz, vb);
    const rRes = resolveTiming(restNotes, rSeq, defaultTokenDurations(rSeq, 1.0), sr, frameHz, 42000);
    expect(rRes.tokens).toEqual(["SP", "a", "SP", "i", "SP"]);

    // 3. Long 20-note phrase keeps end alignment within +-1 frame (no cumulative rounding drift).
    const longNotes: RenderNote[] = Array.from({ length: 20 }, (_, i) => ({
      start: i * 16000,
      end: i * 16000 + 14400, // 333ms grid, 300ms note (33ms gate gap)
      pitch: 60 + (i % 5),
      velocity: 0.8,
      lyric: { surface: "さ", reading: "さ", language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: i === 0, phrase_end: i === 19 },
      phonemes: [],
      curves: [],
    }));
    const lSeq = buildPhraseSequence(longNotes, sr, frameHz, vb);
    const lRes = resolveTiming(longNotes, lSeq, defaultTokenDurations(lSeq, 1.0), sr, frameHz, 20 * 16000);
    expect(lRes.tokens.filter((t) => t === "SP").length).toBe(2); // leading + trailing only
    // Frame index where the last phoneme ends must match last note end within 1 frame.
    const framesBeforeTrailingSp = lRes.totalFrames - Number(lRes.tokenDurFrames.at(-1)!);
    const actualLastEndSec = lRes.originSec + framesBeforeTrailingSp / frameHz;
    const expectedLastEndSec = longNotes.at(-1)!.end / sr;
    expect(Math.abs(actualLastEndSec - expectedLastEndSec)).toBeLessThanOrEqual(1 / frameHz);
  });
});

describe("curves, RNG, resampler, and WebGPU guard", () => {
  it("applies pitch_curve and resamples parameter lanes", () => {
    const notes: RenderNote[] = [
      {
        start: 0,
        end: 48000,
        pitch: 60,
        velocity: 1,
        phonemes: [],
        curves: [{ expression: EXPRESSION_PITCH, points: [[0, 0], [24000, 2], [48000, 0]] }],
      },
    ];
    const { midi } = buildBasePitchMidi(notes, 100, 0, 100, 48000);
    expect(midi[0]).toBeCloseTo(60, 2);
    expect(midi[50]).toBeCloseTo(62, 2);

    const lane = sampleParamFrames([{ id: PARAM.GENDER, control_hz: 10, values: [0, 1] }], PARAM.GENDER, 0, 10, 0, 100);
    expect(lane[0]).toBeCloseTo(0, 3);
    expect(lane[5]).toBeCloseTo(0.5, 3);
  });

  it("produces deterministic Gaussian noise for the same seed", () => {
    const s = hashSeed("phrase-1", 7);
    const a = new DeterministicRng(s).fillNormal(new Float32Array(16));
    const b = new DeterministicRng(s).fillNormal(new Float32Array(16));
    expect(Array.from(a)).toEqual(Array.from(b));
  });

  it("resamples 44.1 kHz sine cleanly to 48 kHz", () => {
    const sr1 = 44100;
    const sr2 = 48000;
    const src = new Float32Array(4410);
    for (let i = 0; i < src.length; i++) src[i] = Math.sin((2 * Math.PI * 440 * i) / sr1);
    const dst = resampleAudio(src, sr1, sr2);
    expect(dst.length).toBe(4800);
    // Check mid-section amplitude & zero NaNs
    let peak = 0;
    for (let i = 100; i < dst.length - 100; i++) {
      expect(Number.isFinite(dst[i])).toBe(true);
      peak = Math.max(peak, Math.abs(dst[i]));
    }
    expect(peak).toBeGreaterThan(0.95);
    expect(peak).toBeLessThan(1.05);
  });

  it("fails explicitly when WebGPU is unavailable (no CPU fallback)", async () => {
    // In Node test environment navigator.gpu is undefined.
    await expect(requireWebGpu()).rejects.toThrow(/requires WebGPU/i);
  });

  it("matches OpenUtau C-G-V glide onset, 8-frame padding, rest MIDI interpolation, mel_base, and legacy speedup", async () => {
    const blob = makeZip([
      {
        path: "dsconfig.yaml",
        body: [
          "acoustic: acoustic.onnx",
          "mel_base: 10",
          "use_continuous_acceleration: false",
          "use_shallow_diffusion: true",
          "max_depth: 600",
          "augmentation_args:",
          "  random_pitch_shifting:",
          "    range: [-12, 5]",
        ].join("\n"),
      },
      { path: "acoustic.onnx", body: new Uint8Array([1]) },
      { path: "dsvocoder/vocoder.yaml", body: "model: voc.onnx\nmel_base: e\n" },
      { path: "dsvocoder/voc.onnx", body: new Uint8Array([1]) },
      { path: "phonemes.txt", body: "SP\nAP\na\ni\nk\ny\n" },
      {
        path: "dsdict-ja.yaml",
        body: [
          "symbols:",
          "  - { symbol: a, type: vowel }",
          "  - { symbol: k, type: stop }",
          "  - { symbol: y, type: semivowel }",
          "entries:",
          "  - { grapheme: きゃ, phonemes: [k, y, a] }",
          "  - { grapheme: あ, phonemes: [a] }",
        ].join("\n"),
      },
    ]);
    const vb = await loadVoicebank(blob);
    expect(vb.config.acousticMelBase).toBe("10");
    expect(vb.config.vocoderMelBase).toBe("e");
    expect(vb.config.useVariableDepth).toBe(true);
    expect(vb.config.maxDepth).toBeCloseTo(0.6, 5);
    expect(vb.config.keyShiftRange).toEqual([-12, 5]);

    // C-G-V ("きゃ" = [k, y, a]): only "k" leads before note start; "y" + "a" stay inside the note.
    const sr = 48000;
    const notes: RenderNote[] = [
      {
        start: 0,
        end: 19200,
        pitch: 60,
        velocity: 0.8,
        lyric: { surface: "きゃ", reading: "きゃ", language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: true, phrase_end: false },
        phonemes: [],
        curves: [],
      },
      {
        start: 28800, // 200 ms rest gap
        end: 48000,
        pitch: 67,
        velocity: 0.8,
        lyric: { surface: "あ", reading: "あ", language: "ja-JP", index: 0, count: 1, word_after: true, phrase_start: false, phrase_end: true },
        phonemes: [],
        curves: [],
      },
    ];
    const seq = buildPhraseSequence(notes, sr, vb.config.frameHz, vb);
    expect(seq.notePhonemes[0].phonemes).toEqual(["k", "y", "a"]);
    expect(seq.notePhonemes[0].consonantCount).toBe(1); // "k" precedes, "y" + "a" start the note
    expect(seq.wordDiv).toEqual(BigInt64Array.from([2n, 2n, 1n, 1n])); // [SP, k], [y, a], [SP], [a]

    const res = resolveTiming(notes, seq, defaultTokenDurations(seq, 1.0), sr, vb.config.frameHz, 48000);
    // OpenUtau headFrames = 8, tailFrames = 8
    expect(res.tokenDurFrames[0]).toBe(8n);
    expect(res.tokenDurFrames[res.tokenDurFrames.length - 1]).toBe(8n);
    // Rest-group note_midi interpolation: [head(60), note0(60), rest(60), note1(67), tail(67)]
    expect(Array.from(res.noteRest)).toEqual([1, 0, 1, 0, 1]);
    expect(Array.from(res.noteMidi)).toEqual([60, 60, 60, 67, 67]);

    // Legacy speedup divisor helper (1000 % speedup === 0)
    expect(legacySpeedupForSteps(20)).toBe(50);
    expect(legacySpeedupForSteps(30)).toBe(25); // floor(1000/30)=33 -> largest divisor of 1000 <= 33 is 25
    expect(1000 % legacySpeedupForSteps(17)).toBe(0);
  });

  it("supports OpenUtau gender scaling, per-module resamplePaddedCurve, multilingual dictionaries, and +~/AP tokens", async () => {
    // OpenUtau GENC scaling (range [-12, 5])
    expect(scaleOpenUtauGender(1.0, [-12, 5])).toBeCloseTo(2.4, 5);
    expect(scaleOpenUtauGender(-1.0, [-12, 5])).toBeCloseTo(-1.0, 5);
    expect(scaleOpenUtauGender(-0.5, [0, 5])).toBe(0);

    // ResamplePaddedCurve preserves head, body, and tail separately across different frame rates
    const src = new Float32Array(26); // head 8 + body 10 + tail 8
    src.fill(60, 0, 8);
    for (let i = 0; i < 10; i++) src[8 + i] = 60 + i;
    src.fill(70, 18, 26);
    const dst = resamplePaddedCurve(src, 36, 8, 8, 8, 8, 10, 5); // double frame rate -> body 20 frames
    expect(dst.length).toBe(36);
    expect(dst[0]).toBeCloseTo(60, 3);
    expect(dst[8]).toBeCloseTo(60, 3);
    expect(dst[35]).toBeCloseTo(70, 3);

    // Multilingual dictionary lazy loading + per-module frameHz + vocoder pitch_controllable
    const blob = makeZip([
      { path: "dsconfig.yaml", body: "acoustic: acoustic.onnx\nsample_rate: 44100\nhop_size: 512\n" },
      { path: "dspitch/dsconfig.yaml", body: "pitch: pitch.onnx\nsample_rate: 44100\nhop_size: 256\n" },
      { path: "dsvocoder/vocoder.yaml", body: "model: voc.onnx\npitch_controllable: true\n" },
      { path: "acoustic.onnx", body: new Uint8Array([1]) },
      { path: "dspitch/pitch.onnx", body: new Uint8Array([1]) },
      { path: "dsvocoder/voc.onnx", body: new Uint8Array([1]) },
      { path: "phonemes.txt", body: "SP\nAP\nja/a\nen/hh\nen/eh\nen/l\nen/ow\n" },
      { path: "languages.json", body: '{"en": 3, "ja": 7}' },
      {
        path: "dsdur/dsdict-en.yaml",
        body: [
          "symbols:",
          "  - { symbol: en/eh, type: vowel }",
          "  - { symbol: en/ow, type: vowel }",
          "  - { symbol: en/hh, type: fricative }",
          "  - { symbol: en/l, type: liquid }",
          "entries:",
          "  - { grapheme: hello, phonemes: [en/hh, en/eh, en/l, en/ow] }",
        ].join("\n"),
      },
    ]);
    const vb = await loadVoicebank(blob);
    expect(vb.config.pitchFrameHz).toBeCloseTo(44100 / 256, 3);
    expect(vb.config.vocoderPitchControllable).toBe(true);
    expect(vb.dictionariesByLang.has("en")).toBe(false); // lazy!

    const notes: RenderNote[] = [
      {
        start: 0,
        end: 24000,
        pitch: 64,
        velocity: 0.85,
        lyric: { surface: "hello", reading: "hello", language: "en-US", index: 0, count: 1, word_after: true, phrase_start: true, phrase_end: false },
        phonemes: [],
        curves: [],
      },
      {
        start: 24000,
        end: 36000,
        pitch: 66,
        velocity: 0.85,
        lyric: { surface: "+~", reading: "+~", language: "en-US", index: 0, count: 1, word_after: true, phrase_start: false, phrase_end: false },
        phonemes: [],
        curves: [],
      },
      {
        start: 36000,
        end: 44000,
        pitch: 66,
        velocity: 0.85,
        lyric: { surface: "br", reading: "br", language: "en-US", index: 0, count: 1, word_after: true, phrase_start: false, phrase_end: true },
        phonemes: [],
        curves: [],
      },
    ];
    await preparePhraseLanguages(notes, "auto", vb);
    expect(vb.dictionariesByLang.has("en")).toBe(true);
    const seq = buildPhraseSequence(notes, 48000, vb.config.durFrameHz, vb, "auto");
    expect(seq.notePhonemes[0].lang).toBe("en");
    expect(seq.notePhonemes[0].phonemes).toEqual(["en/hh", "en/eh", "en/l", "en/ow"]);
    expect(seq.notePhonemes[1].phonemes).toEqual(["en/ow"]); // +~ slur extends last vowel
    expect(seq.notePhonemes[2].phonemes).toEqual(["AP"]); // br -> AP breath
    expect(Array.from(encodeTokens(seq.tokens, vb, "dur").languageIds)).toEqual([0n, 3n, 3n, 3n, 3n, 3n, 0n]);
  });
});

// Expected values come from the sources of OpenUtau.Core/DiffSinger (and Api/G2pDictionary.cs), not from this renderer.
describe("voicebank handling that matches OpenUtau", () => {
  const model = new Uint8Array([1]);
  const emb = (value: number, size = 2) => new Uint8Array(new Float32Array(size).fill(value).buffer);
  /** A voicebank with the given files added to, or replacing, a minimal one. */
  const load = (files: Record<string, string | Uint8Array>, vocoder?: Blob) => {
    const all: Record<string, string | Uint8Array> = {
      "dsconfig.yaml": "acoustic: acoustic.onnx\n",
      "acoustic.onnx": model,
      "vocoder.onnx": model,
      "phonemes.txt": "SP\nAP\na\nk\nr\n",
      ...files,
    };
    return loadVoicebank(makeZip(Object.entries(all).map(([path, body]) => ({ path, body }))), vocoder);
  };
  const note = (surface: string, start: number, end: number, extra: { pitch?: number; language?: string; index?: number } = {}): RenderNote => ({
    start,
    end,
    pitch: extra.pitch ?? 60,
    velocity: 0.8,
    lyric: { surface, reading: surface, language: extra.language ?? "ja-JP", index: extra.index ?? 0, count: 1, word_after: true, phrase_start: true, phrase_end: true },
    phonemes: [],
    curves: [],
  });

  it("treats liquid and semivowel as glides, so r before a vowel is not a vowel", async () => {
    const vb = await load({
      "dsdur/dsdict.yaml": [
        "symbols:",
        "  - { symbol: a, type: vowel }",
        "  - { symbol: k, type: stop }",
        "  - { symbol: r, type: liquid }",
        "  - { symbol: w, type: semivowel }",
        "  - { symbol: y, type: glide }", // not a type of OpenUtau
        "entries:",
        "  - { grapheme: ra, phonemes: [r, a] }",
        "  - { grapheme: kra, phonemes: [k, r, a] }",
      ].join("\n"),
    });
    const dict = vb.dictionariesByLang.get("default");
    expect(["a", "r", "w", "y", "SP", "AP"].map((p) => symbolKind(dict, p))).toEqual(["vowel", "glide", "glide", "other", "vowel", "vowel"]);
    const seq = buildPhraseSequence([note("ra", 0, 24000), note("kra", 24000, 48000)], 48000, 86, vb);
    expect(seq.notePhonemes.map((n) => n.phonemes)).toEqual([["r", "a"], ["k", "r", "a"]]);
    // "r" leads the first note. In consonant-glide-vowel, the glide starts the note.
    expect(seq.notePhonemes.map((n) => n.consonantCount)).toEqual([1, 1]);
  });

  it("uses mel_base 10 for the acoustic model and the vocoder when they do not say it", async () => {
    const omitted = await load({});
    expect([omitted.config.acousticMelBase, omitted.config.vocoderMelBase]).toEqual(["10", "10"]);
    const natural = await load({
      "dsconfig.yaml": "acoustic: acoustic.onnx\nmel_base: e\n",
      "dsvocoder/vocoder.yaml": "model: v.onnx\n",
      "dsvocoder/v.onnx": model,
    });
    expect([natural.config.acousticMelBase, natural.config.vocoderMelBase]).toEqual(["e", "10"]);
    const external = makeZip([{ path: "vocoder.yaml", body: "model: v.onnx\n" }, { path: "v.onnx", body: model }]);
    expect((await load({ "dsconfig.yaml": "acoustic: acoustic.onnx\nmel_base: e\n" }, external)).config.vocoderMelBase).toBe("10");
  });

  it("numbers phonemes by line, also after empty lines", async () => {
    const vb = await load({ "phonemes.txt": "SP\r\n\r\nAP\r\na\r\n" });
    expect(Array.from(encodeTokens(["SP", "AP", "a"], vb, "acoustic").tokenIds)).toEqual([0n, 2n, 3n]);
  });

  it("gives each model the IDs of its own phoneme and language tables", async () => {
    const files: Record<string, string | Uint8Array> = {
      "phonemes.txt": "SP\nja/a\n",
      "languages.json": '{"ja": 1}',
    };
    ["dsdur", "dspitch", "dsvariance"].forEach((dir, i) => {
      files[`${dir}/dsconfig.yaml`] = "phonemes: phonemes.json\nlanguages: languages.json\nlinguistic: linguistic.onnx\n";
      files[`${dir}/linguistic.onnx`] = model;
      files[`${dir}/phonemes.json`] = JSON.stringify({ SP: 0, "ja/a": 10 + i });
      files[`${dir}/languages.json`] = JSON.stringify({ ja: 20 + i });
    });
    const vb = await load(files);
    const ids = (["acoustic", "dur", "pitch", "variance"] as const).map((m) => {
      const { tokenIds, languageIds } = encodeTokens(["SP", "ja/a"], vb, m);
      return [...tokenIds, ...languageIds].map(Number);
    });
    expect(ids).toEqual([[0, 1, 0, 1], [0, 10, 0, 20], [0, 11, 0, 21], [0, 12, 0, 22]]);
  });

  it("gives phonemes without a language prefix language 0", async () => {
    const vb = await load({ "phonemes.txt": "SP\na\nja/a\n", "languages.json": '{"ja": 7}' });
    expect(Array.from(encodeTokens(["SP", "a", "ja/a"], vb, "acoustic").languageIds)).toEqual([0n, 0n, 7n]);
  });

  const speakerFiles = {
    "a_other.emb": emb(9),
    "dsconfig.yaml": "acoustic: acoustic.onnx\nhidden_size: 2\nspeakers:\n  - embeds/normal\n  - embeds/high\n  - embeds/soft\n",
    "embeds/soft.emb": emb(3),
    "embeds/high.emb": emb(2),
    "embeds/normal.emb": emb(1),
  };
  const subbanks = (...banks: [color: string, suffix: string][]) =>
    ["name: Sora", "subbanks:", ...banks.map(([c, x]) => `- color: "${c}"\n  suffix: ${x}\n  tone_ranges:\n  - C1-B7`)].join("\n");

  it("selects the default speaker as each model of OpenUtau does, not by the order in the archive", async () => {
    const plain = await load(speakerFiles);
    expect(Array.from(speakerEmbeddingLane(plain, "acoustic", null, 0, 2))).toEqual([1, 1, 1, 1]);

    const mixed = await load({ ...speakerFiles, "character.yaml": subbanks(["Soft", "soft"], ["", "high"], ["", "normal"]) });
    expect((["acoustic", "pitch", "variance", "dur"] as const).map((m) => defaultSpeaker(mixed.subbanks, m))).toEqual(["high", "high", "high", "soft"]);
    expect(speakerEmbeddingLane(mixed, "acoustic", null, 0, 1)[0]).toBe(2);
    // Without an uncolored subbank, the first color in sorted order counts.
    const colored = await load({ ...speakerFiles, "character.yaml": subbanks(["Soft", "soft"], ["Normal", "normal"]) });
    expect([defaultSpeaker(colored.subbanks, "acoustic"), defaultSpeaker(colored.subbanks, "dur")]).toEqual(["normal", "soft"]);
    // A suffix that matches no speaker means the first one.
    const unknown = await load({ ...speakerFiles, "character.yaml": subbanks(["", "gone"]) });
    expect(speakerEmbeddingLane(unknown, "acoustic", null, 0, 1)[0]).toBe(1);
  });

  it("uses the chosen speakers and reports a name that the voicebank does not have", async () => {
    const vb = await load({
      ...speakerFiles,
      "dsdur/dsconfig.yaml": "hidden_size: 2\nspeakers: [dur/normal, dur/soft]\n",
      "dsdur/dur/normal.emb": emb(11),
      "dsdur/dur/soft.emb": emb(13),
    });
    const lane = (module: "acoustic" | "dur", speaker: string, speaker_b?: string) =>
      speakerEmbeddingLane(vb, module, { speaker, speaker_b }, 0.5, 1)[0];
    expect([lane("acoustic", "soft"), lane("acoustic", "soft", "high"), lane("dur", "soft")]).toEqual([3, 2.5, 13]);
    expect(lane("dur", "embeds/soft")).toBe(13); // the same speaker in the folder of another model
    expect(lane("dur", "soft", "high")).toBe(13); // no blend where the model lacks the second speaker
    expect(() => lane("acoustic", "gone")).toThrow(/"gone" is not in this voicebank.*embeds\/normal/);
    expect(() => lane("acoustic", "soft", "gone")).toThrow(/"gone" is not in this voicebank/);
    expect(lane("acoustic", "Soft")).toBe(3); // the menu shows the file name, whose letter case may differ
    expect(() => lane("acoustic", "other/soft")).toThrow(/not in this voicebank/);
    expect(speakerIndex(["embeds/normal", "embeds/high"], "embeds/high")).toBe(1);
    expect(speakerIndex(["embeds/normal", "embeds/high"], "gh")).toBe(-1);
    expect(speakerIndex(["high"], "embeds/high")).toBe(-1);
  });

  it("finds speakers whose names look like numbers", async () => {
    const vb = await load({ "dsconfig.yaml": "acoustic: acoustic.onnx\nhidden_size: 2\nspeakers: [01, 1.10, 1e3]\n", "01.emb": emb(1), "1.10.emb": emb(2), "1e3.emb": emb(3) });
    expect(["01", "1.10", "1e3"].map((speaker) => speakerEmbeddingLane(vb, "acoustic", { speaker }, 0, 1)[0])).toEqual([1, 2, 3]);
  });

  it("prefers the bundled dsvocoder over the vocoder that dsconfig.yaml names", async () => {
    const files = {
      "dsconfig.yaml": "acoustic: acoustic.onnx\nvocoder: other\n",
      "other/vocoder.yaml": "model: o.onnx\n",
      "other/o.onnx": model,
    };
    expect((await load(files)).config.vocoderPath).toBe("other/o.onnx");
    const both = await load({ ...files, "dsvocoder/vocoder.yaml": "model: v.onnx\n", "dsvocoder/v.onnx": model });
    expect(both.config.vocoderPath).toBe("dsvocoder/v.onnx");
    // Settings of a vocoder whose model is missing do not apply to the next one.
    const broken = await load({
      "dsconfig.yaml": "acoustic: acoustic.onnx\nmel_base: e\nvocoder: other.onnx\n",
      "other.onnx": model,
      "dsvocoder/vocoder.yaml": "model: gone.onnx\nhop_size: 256\n",
    });
    // Without `model`, the settings belong to the model beside them.
    const unnamed = await load({ "dsvocoder/vocoder.yaml": "hop_size: 256\nmel_base: e\n", "dsvocoder/vocoder.onnx": model });
    expect([unnamed.config.vocoderPath, unnamed.config.hopSize, unnamed.config.vocoderMelBase]).toEqual(["dsvocoder/vocoder.onnx", 256, "e"]);
    // OpenUtau reads model.onnx when `model` is omitted. The other models of the voicebank are never the vocoder.
    const settings = "hop_size: 256\n";
    const selected = async (files: Record<string, string | Uint8Array>) => {
      const { vocoderPath, hopSize } = (await load(files)).config;
      return [vocoderPath, hopSize];
    };
    expect(await selected({ "dsvocoder/vocoder.yaml": settings, "dsvocoder/extra.onnx": model, "dsvocoder/model.onnx": model })).toEqual(["dsvocoder/model.onnx", 256]);
    expect(await selected({ "vocoder.yaml": settings, "vocoder.onnx": model })).toEqual(["vocoder.onnx", 256]);
    expect(await selected({ "dsconfig.yaml": "acoustic: model.onnx\n", "model.onnx": model, "vocoder.yaml": settings })).toEqual(["vocoder.onnx", 256]);
    expect(await selected({ "dsconfig.yaml": "acoustic: model.onnx\n", "model.onnx": model, "dsvocoder/vocoder.yaml": settings, "dsvocoder/vocoder.onnx": model })).toEqual(["dsvocoder/vocoder.onnx", 256]);
    const nested = { "bank/dsconfig.yaml": "acoustic: acoustic.onnx\nvocoder: vocoder.yaml\n", "bank/acoustic.onnx": model, "bank/phonemes.txt": "SP\na\n", "bank/vocoder.yaml": settings };
    await expect(loadVoicebank(makeZip(Object.entries(nested).map(([path, body]) => ({ path, body }))))).rejects.toThrow(/No vocoder found/);
    expect(await selected({ "dsconfig.yaml": "acoustic: acoustic.onnx\nvocoder: nsf\n", "nsf/vocoder.yaml": settings, "nsf/nsf.onnx": model })).toEqual(["nsf/nsf.onnx", 256]);
    expect([broken.config.vocoderPath, broken.config.hopSize, broken.config.vocoderMelBase]).toEqual(["other.onnx", 512, "e"]);
    // A vocoder that the user chose comes before both (specification §5).
    const external = makeZip([{ path: "vocoder.yaml", body: "model: x.onnx\nhop_size: 256\n" }, { path: "x.onnx", body: new Uint8Array([7]) }]);
    const chosen = await load({ "dsvocoder/vocoder.yaml": "model: v.onnx\n", "dsvocoder/v.onnx": model }, external);
    expect([Array.from(chosen.externalVocoder!.bytes), chosen.config.hopSize]).toEqual([[7], 256]);
  });

  it("uses only the dictionary of the language, and the untagged one without it", async () => {
    const entry = (word: string, ph: string) => `entries:\n  - { grapheme: ${word}, phonemes: [${ph}] }\n`;
    const vb = await load({
      "dsdur/dsdict.yaml": entry("common", "a"),
      "dsdur/dsdict-en.yaml": entry("hello", "k"),
      "dspitch/dsdict-en.yaml": entry("pitch", "r"),
    });
    expect([...(await vb.ensureLanguageLoaded("en")).entries.keys()]).toEqual(["hello"]);
    expect([...(await vb.ensureLanguageLoaded("fr")).entries.keys()]).toEqual(["common"]);
    const yue = await load({ "dsdur/dsdict.yaml": entry("common", "a"), "dsdur/dsdict-zh-yue.yaml": entry("jyut", "a") });
    expect([...(await yue.ensureLanguageLoaded("zh")).entries.keys()]).toEqual(["common"]);
    expect([...(await yue.ensureLanguageLoaded("yue")).entries.keys()]).toEqual(["jyut"]);

    // Names as real voicebanks have them. OpenUtau reads French and German from these two; it knows no "brapa" or "en-tgm".
    const named = await load({
      "dsdur/dsdict-brapa.yaml": entry("brapa", "a"),
      "dsdur/dsdict-en-tgm.yaml": entry("tgm", "a"),
      "dsdur/dsdict-fr-millefeuille.yaml": entry("french", "a"),
      "dsdur/dsdict-de-marzipan.yaml": entry("marzipan", "a"),
      "dsdur/dsdict-de.yaml": entry("german", "a"),
    });
    const words = async (lang: string) => [...(await named.ensureLanguageLoaded(lang)).entries.keys()];
    expect(await Promise.all(["fr", "de", "en", "it"].map(words))).toEqual([["french"], ["german"], [], []]);
  });

  it("does not look into the untagged dictionary, or one outside dsdur, for a language that has its own", async () => {
    const entry = (word: string, ph: string) => `entries:\n  - { grapheme: ${word}, phonemes: [${ph}] }\n`;
    const vb = await load({
      "phonemes.txt": "SP\nAP\na\nk\nr\nq\n",
      "dsdict-en.yaml": entry("word", "k"),
      "dsdur/dsdict.yaml": entry("common", "q"),
      "dsdur/dsdict-en.yaml": entry("word", "r"),
    });
    const notes = ["word", "common"].map((w, i) => note(w, i * 24000, (i + 1) * 24000, { language: "en-US" }));
    await preparePhraseLanguages(notes, "auto", vb);
    const [word, common] = buildPhraseSequence(notes, 48000, 86, vb).notePhonemes;
    expect(word.phonemes).toEqual(["r"]);
    expect(common.phonemes).not.toContain("q");
  });

  it("reads a tagged lyric with the untagged dictionary when its language has none", async () => {
    const entry = (word: string, ph: string) => `entries:\n  - { grapheme: ${word}, phonemes: [${ph}] }\n`;
    const files = {
      "phonemes.txt": "SP\nAP\na\nk\nr\n",
      "dsdur/dsdict.yaml": `${entry("你", "k")}  - { grapheme: ni, phonemes: [r] }\n`,
      "dsdur/dsdict-ja.yaml": entry("か", "a"),
    };
    const sing = async (extra: Record<string, string>, ...notes: RenderNote[]) => {
      const vb = await load({ ...files, ...extra });
      await preparePhraseLanguages(notes, "auto", vb);
      return buildPhraseSequence(notes, 48000, 86, vb).notePhonemes.map((n) => n.phonemes);
    };
    const tagged = [note("你", 0, 24000, { language: "zh-CN" }), note("ni", 24000, 48000, { language: "zh" })];
    expect(await sing({}, ...tagged)).toEqual([["k"], ["r"]]);
    expect(await sing({ "dsdur/dsdict-en.yaml": entry("ni", "a") }, ...tagged)).toEqual([["k"], ["r"]]);
    // "und" is what the host sends for a lyric without a language. The script tells it, whatever the punctuation; a word
    // that only the untagged dictionary has is found too, but the Japanese one comes first.
    const words = ["你。", "hello!", "愛", "ni"].map((w, i) => note(w, i * 24000, (i + 1) * 24000, { language: "und" }));
    const untagged = {
      "dsdur/dsdict.yaml": `${files["dsdur/dsdict.yaml"]}  - { grapheme: 愛, phonemes: [r] }\n  - { grapheme: hello, phonemes: [r] }\n`,
      "dsdur/dsdict-ja.yaml": entry("愛", "a"),
    };
    expect(await sing(untagged, ...words)).toEqual([["k"], ["r"], ["a"], ["r"]]);
    expect(await sing({ ...untagged, "dsdur/dsdict-en.yaml": entry("hello", "k") }, ...words.slice(0, 3))).toEqual([["k"], ["k"], ["a"]]);
  });

  it("uses the IDs of the model whose encoder runs", async () => {
    const vb = await load({
      "dsdur/dsconfig.yaml": "phonemes: phonemes.json\nlinguistic: linguistic.onnx\n",
      "dsdur/linguistic.onnx": model,
      "dsdur/phonemes.json": '{"SP": 0, "a": 10}',
      "dspitch/dsconfig.yaml": "phonemes: phonemes.json\n", // no encoder of its own
      "dspitch/phonemes.json": '{"SP": 0, "a": 11}',
    });
    expect(Array.from(encodeTokens(["a"], vb, "pitch").tokenIds)).toEqual([10n]);
    const variance = async (cfg: string) => {
      const shared = await load({
        "dspitch/dsconfig.yaml": "phonemes: phonemes.json\nlinguistic: linguistic.onnx\n",
        "dspitch/linguistic.onnx": model,
        "dspitch/phonemes.json": '{"SP": 0, "a": 11}',
        "dsvariance/dsconfig.yaml": `phonemes: phonemes.json\n${cfg}`,
        "dsvariance/phonemes.json": '{"SP": 0, "a": 12}',
      });
      return Number(encodeTokens(["a"], shared, "variance").tokenIds[0]);
    };
    // A model that names an encoder keeps its own table, even when it is the file of another model.
    expect([await variance(""), await variance("linguistic: ../dspitch/linguistic.onnx\n")]).toEqual([11, 12]);
  });

  it("reads a lyric that is phonemes itself, with or without the language prefix, and never as similar ones", async () => {
    const vb = await load({
      "phonemes.txt": "SP\nAP\nja/a\nes/ch\nes/o\nes/l\nes/a\n",
      "dsdur/dsdict-es.yaml": "entries:\n  - { grapheme: mal, phonemes: [es/zz] }\n",
    });
    const lyrics = ["ch", "o l a", "es/ch", "mal"];
    const notes = lyrics.map((w, i) => note(w, i * 24000, (i + 1) * 24000, { language: "es-ES" }));
    await preparePhraseLanguages(notes, "auto", vb);
    const seq = buildPhraseSequence(notes, 48000, 86, vb);
    expect(seq.notePhonemes.map((n) => n.phonemes)).toEqual([["es/ch"], ["es/o", "es/l", "es/a"], ["es/ch"], ["SP"]]);
  });

  it("leaves out dictionary phonemes that are unknown, and looks a lyric up before it reads it as a phoneme", async () => {
    const vb = await load({
      "phonemes.txt": "SP\nAP\na\nn\nk\nr\n9\n",
      "dsdur/dsdict.yaml": [
        "symbols:",
        "  - { symbol: a, type: vowel }",
        "  - { symbol: k, type: stop }",
        "  - { symbol: N, type: vowel }",
        "  - { symbol: 9, type: vowel }",
        "entries:",
        "  - { grapheme: ka, phonemes: [N, k, r, a] }", // N is not in the table, r is not a symbol
        "  - { grapheme: a, phonemes: [k, a] }",
        "  - { grapheme: keu, phonemes: [k, 9] }",
        "  - { grapheme: ん, phonemes: [N] }",
      ].join("\n"),
    });
    const seq = buildPhraseSequence([note("ka", 0, 24000), note("a", 24000, 48000), note("keu", 48000, 72000), note("ん", 72000, 96000)], 48000, 86, vb);
    expect(seq.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["k", "a"], ["k", "9"], ["SP"]]);
    expect(seq.notePhonemes[2].consonantCount).toBe(1);
    // The same word in katakana, or with a prolonged vowel, gets no similar phoneme either.
    const variants = buildPhraseSequence([note("ン", 0, 24000), note("んー", 24000, 48000)], 48000, 86, vb);
    expect(variants.notePhonemes.map((n) => n.phonemes)).toEqual([["SP"], ["SP"]]);
  });

  it("keeps a phrase going when the voicebank lacks the phonemes of a lyric", async () => {
    const english = await load({ "phonemes.txt": "SP\nAP\nen/hh\nen/ow\n" });
    const seq = buildPhraseSequence([note("en/ow", 0, 24000), note("ラ", 24000, 48000)], 48000, 86, english);
    expect(seq.tokens).toEqual(["SP", "en/ow", "SP"]);
    expect(() => encodeTokens(seq.tokens, english, "dur")).not.toThrow();

    const noCl = await load({});
    const geminate = buildPhraseSequence([note("っか", 0, 48000), note("っ", 48000, 60000), note("か", 60000, 72000, { index: 1 })], 48000, 86, noCl);
    expect(geminate.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["SP"], ["SP"]]);
    // A breath is held, not followed by the vowel before it, as OpenUtau gives a "+" note to the lyric that it extends.
    const breath = buildPhraseSequence(["か", "br", "+", "+~"].map((w, i) => note(w, i * 24000, (i + 1) * 24000)), 48000, 86, noCl);
    expect(breath.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["AP"], ["AP"], ["AP"]]);
    expect(geminate.notePhonemes[0].consonantCount).toBe(1);
  });

  it("feeds each model its own IDs and speaker", async () => {
    const files: Record<string, string | Uint8Array> = {
      "dsconfig.yaml": "acoustic: acoustic.onnx\nhidden_size: 1\nspeakers: [s]\n",
      "phonemes.txt": "SP\na\n",
      "s.emb": emb(1, 1),
    };
    ["dsdur", "dspitch", "dsvariance"].forEach((dir, i) => {
      files[`${dir}/dsconfig.yaml`] = "phonemes: phonemes.json\nlinguistic: linguistic.onnx\nhidden_size: 1\nspeakers: [s]\n";
      files[`${dir}/linguistic.onnx`] = model;
      files[`${dir}/phonemes.json`] = JSON.stringify({ SP: 0, a: 10 + i });
      files[`${dir}/s.emb`] = emb(10 + i, 1);
    });
    const vb = await load(files);
    class Tensor {
      constructor(readonly type: string, readonly data: ArrayLike<number | bigint>, readonly dims: readonly number[]) {}
    }
    const seen: Record<string, { a?: number; speaker?: number; mel?: number }> = {};
    const session = (name: string, inputNames: string[], output: string) => ({
      inputNames,
      async run(feeds: Record<string, Tensor>) {
        seen[name] = {
          a: feeds.tokens && Number(Array.from(feeds.tokens.data).find((id) => Number(id) !== 0)),
          speaker: feeds.spk_embed && Number(feeds.spk_embed.data[0]),
          mel: feeds.mel && Number(feeds.mel.data[0]),
        };
        const length = Object.values(feeds)[0].dims[1];
        return { [output]: new Tensor("float32", new Float32Array(length).fill(1), [1, length]) };
      },
    });
    const sessions = {
      vb,
      linguisticDur: session("linguisticDur", ["tokens"], "encoder_out"),
      linguisticPitch: session("linguisticPitch", ["tokens"], "encoder_out"),
      linguisticVariance: session("linguisticVariance", ["tokens"], "encoder_out"),
      duration: session("duration", ["ph_midi", "spk_embed"], "ph_dur_pred"),
      pitch: session("pitch", ["pitch", "spk_embed"], "pitch_pred"),
      variance: session("variance", ["pitch", "spk_embed"], "energy_pred"),
      acoustic: session("acoustic", ["f0", "tokens", "spk_embed"], "mel"),
      vocoder: session("vocoder", ["mel"], "waveform"),
    } as unknown as VoicebankSessions;
    const request = { sample_rate: 48000, length: 24000, notes: [note("a", 0, 24000)], parameters: [], state: null };
    const render = () => synthesizePhrase({ ort: { Tensor } } as unknown as WebGpuRuntime, sessions, request, {
      signal: new AbortController().signal,
      progress: () => {},
    });
    await render();
    expect(seen).toMatchObject({
      linguisticDur: { a: 10 },
      linguisticPitch: { a: 11 },
      linguisticVariance: { a: 12 },
      acoustic: { a: 1, speaker: 1 },
      duration: { speaker: 10 },
      pitch: { speaker: 11 },
      variance: { speaker: 12 },
    });
    // The mel is converted between the bases of the two models (DiffSingerRenderer.cs).
    for (const [acoustic, vocoder, factor] of [["e", "10", 0.434294], ["10", "e", 2.30259], ["e", "e", 1]] as const) {
      Object.assign(vb.config, { acousticMelBase: acoustic, vocoderMelBase: vocoder });
      await render();
      expect(seen.vocoder.mel).toBeCloseTo(factor);
    }
  });

  it("reports missing phonemes and speaker embeddings instead of using others", async () => {
    const vb = await load({
      "dsconfig.yaml": "acoustic: acoustic.onnx\nhidden_size: 2\nspeakers: [other, normal, short]\n",
      "other.emb": emb(5),
      "short.emb": emb(1, 1),
    });
    expect(() => encodeTokens(["zz"], vb, "acoustic")).toThrow(/"zz" is not supported by the acoustic model/);
    expect(() => speakerEmbeddingLane(vb, "acoustic", { speaker: "normal" }, 0, 1)).toThrow(/"normal".*missing/);
    expect(() => speakerEmbeddingLane(vb, "acoustic", { speaker: "short" }, 0, 1)).toThrow(/"short".*too short/);
    const none = await load({});
    expect(() => speakerEmbeddingLane(none, "acoustic", null, 0, 1)).toThrow(/no speakers/);
  });
});
