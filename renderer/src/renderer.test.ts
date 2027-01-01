import { describe, expect, it } from "vitest";
import { deflateRawSync } from "node:zlib";
import { buildPhraseSequence, endFrame, preparePhraseLanguages } from "./phonemizer/index.ts";
import { katakanaToHiragana, phonemizeJapaneseSyllable } from "./phonemizer/ja.ts";
import { applyNoteLoudness, buildBasePitchMidi, resamplePaddedCurve, sampleParamFrames, scaleOpenUtauGender } from "./pipeline/curves.ts";
import { type Model, ResultCache, type VoicebankSessions } from "./pipeline/sessions.ts";
import { legacySpeedupForSteps, synthesizePhrase } from "./pipeline/synth.ts";
import { alignPredictedDurations, defaultTokenDurations, resolveTiming } from "./pipeline/timing.ts";
import { createRenderer } from "./renderer.ts";
import { resampleAudio } from "./resample.ts";
import { DeterministicRng, hashSeed } from "./rng.ts";
import { EXPRESSION_PITCH, PARAM, type RenderNote, type RenderRequest } from "./types.ts";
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
    expect(phonemizeJapaneseSyllable("サ", dict, vocab)).toEqual(["s", "a"]);
    expect(phonemizeJapaneseSyllable("し", dict, vocab)).toEqual(["sh", "i"]);
    expect(phonemizeJapaneseSyllable("ん", dict, vocab)).toEqual(["N"]);
    expect(phonemizeJapaneseSyllable("きー", dict, vocab)).toEqual(["k", "i", "i"]);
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
    // The second note is a melisma: it prolongs the vowel of the first, and has no phoneme of its own.
    expect(seq.notePhonemes[0].phonemes).toEqual(["s", "a"]);
    expect(seq.notePhonemes[1].phonemes).toEqual([]);

    const durs = defaultTokenDurations(seq);
    const resolved = resolveTiming(notes, seq, durs, sr, vb.config.frameHz, 48000);

    expect(resolved.leadSamples).toBeGreaterThan(0);
    expect(resolved.phonemes.length).toBe(2);
    // Check soraoto_dsl phonemesOf invariants
    const [sPh, aPh] = resolved.phonemes;
    expect(sPh.start).toBeLessThan(sPh.base_start); // negative offset moved 's' earlier
    expect(aPh.start).toBeGreaterThan(aPh.base_start); // positive offset moved 'a' later
    expect(sPh.end).toBe(aPh.start); // adjacent boundary moved together
    expect(sPh.start).toBeGreaterThanOrEqual(-resolved.leadSamples);
    expect(aPh.end).toBe(48000);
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
    const durs = defaultTokenDurations(seq);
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
    const legRes = resolveTiming(legato, legSeq, defaultTokenDurations(legSeq), sr, frameHz, 3 * 19200);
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
    const rRes = resolveTiming(restNotes, rSeq, defaultTokenDurations(rSeq), sr, frameHz, 42000);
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
    const lRes = resolveTiming(longNotes, lSeq, defaultTokenDurations(lSeq), sr, frameHz, 20 * 16000);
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

  it("resamples with the exact filter for each position, whether its filters are kept or not", () => {
    const src = Float32Array.from({ length: 600 }, (_, i) => Math.sin(i * i));
    for (const [from, to] of [[44100, 48000], [48000, 44100], [44100, 8000], [44100, 47999], [44100, 44100.5]]) {
      const cutoff = Math.min(1, to / from) * 0.95;
      const exact = Array.from({ length: Math.round((src.length * to) / from) }, (_, i) => {
        const center = (i * from) / to;
        let sum = 0;
        let weights = 0;
        src.forEach((x, j) => {
          const dx = j - center;
          if (Math.abs(dx) > 16) return;
          const u = (Math.PI * (dx + 16)) / 16;
          const win = 0.35875 - 0.48829 * Math.cos(u) + 0.14128 * Math.cos(2 * u) - 0.01168 * Math.cos(3 * u);
          const w = win * (Math.abs(dx) < 1e-9 ? cutoff : Math.sin(Math.PI * dx * cutoff) / (Math.PI * dx));
          sum += x * w;
          weights += w;
        });
        return sum / weights;
      });
      const got = resampleAudio(src, from, to);
      expect(got.length).toBe(exact.length);
      expect(Math.max(...exact.map((x, i) => Math.abs(x - got[i])))).toBeLessThan(1e-5);
    }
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

    const res = resolveTiming(notes, seq, defaultTokenDurations(seq), sr, vb.config.frameHz, 48000);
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
    // OpenUtau GENC scaling (range [-12, 5]): positive shifts down
    expect(scaleOpenUtauGender(1.0, [-12, 5])).toBeCloseTo(-1.0, 5);
    expect(scaleOpenUtauGender(-1.0, [-12, 5])).toBeCloseTo(2.4, 5);
    expect(scaleOpenUtauGender(0.5, [0, 5])).toBe(0);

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
    expect(seq.notePhonemes[1].phonemes).toEqual([]); // +~ prolongs the vowel
    expect(seq.notePhonemes[2].phonemes).toEqual(["AP"]); // br -> AP breath
    expect(Array.from(encodeTokens(seq.tokens, vb, "dur").languageIds)).toEqual([0n, 3n, 3n, 3n, 3n, 0n]);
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
      "dsvocoder/vocoder.yaml": "model: gone.onnx\npitch_controllable: true\n",
    });
    // Without `model`, the settings belong to the model beside them.
    const unnamed = await load({ "dsvocoder/vocoder.yaml": "pitch_controllable: true\nmel_base: e\n", "dsvocoder/vocoder.onnx": model });
    expect([unnamed.config.vocoderPath, unnamed.config.vocoderPitchControllable, unnamed.config.vocoderMelBase]).toEqual(["dsvocoder/vocoder.onnx", true, "e"]);
    // OpenUtau reads model.onnx when `model` is omitted. The other models of the voicebank are never the vocoder.
    const settings = "pitch_controllable: true\n";
    const selected = async (files: Record<string, string | Uint8Array>) => {
      const { vocoderPath, vocoderPitchControllable } = (await load(files)).config;
      return [vocoderPath, vocoderPitchControllable];
    };
    expect(await selected({ "dsvocoder/vocoder.yaml": settings, "dsvocoder/extra.onnx": model, "dsvocoder/model.onnx": model })).toEqual(["dsvocoder/model.onnx", true]);
    expect(await selected({ "vocoder.yaml": settings, "vocoder.onnx": model })).toEqual(["vocoder.onnx", true]);
    expect(await selected({ "dsconfig.yaml": "acoustic: model.onnx\n", "model.onnx": model, "vocoder.yaml": settings })).toEqual(["vocoder.onnx", true]);
    expect(await selected({ "dsconfig.yaml": "acoustic: model.onnx\n", "model.onnx": model, "dsvocoder/vocoder.yaml": settings, "dsvocoder/vocoder.onnx": model })).toEqual(["dsvocoder/vocoder.onnx", true]);
    const nested = { "bank/dsconfig.yaml": "acoustic: acoustic.onnx\nvocoder: vocoder.yaml\n", "bank/acoustic.onnx": model, "bank/phonemes.txt": "SP\na\n", "bank/vocoder.yaml": settings };
    await expect(loadVoicebank(makeZip(Object.entries(nested).map(([path, body]) => ({ path, body }))))).rejects.toThrow(/No vocoder found/);
    expect(await selected({ "dsconfig.yaml": "acoustic: acoustic.onnx\nvocoder: nsf\n", "nsf/vocoder.yaml": settings, "nsf/nsf.onnx": model })).toEqual(["nsf/nsf.onnx", true]);
    expect([broken.config.vocoderPath, broken.config.vocoderPitchControllable, broken.config.vocoderMelBase]).toEqual(["other.onnx", false, "e"]);
    // A vocoder that the user chose comes before both (specification §5).
    const external = makeZip([{ path: "vocoder.yaml", body: "model: x.onnx\npitch_controllable: true\n" }, { path: "x.onnx", body: new Uint8Array([7]) }]);
    const chosen = await load({ "dsvocoder/vocoder.yaml": "model: v.onnx\n", "dsvocoder/v.onnx": model }, external);
    expect([Array.from(chosen.externalVocoder!.bytes), chosen.config.vocoderPitchControllable]).toEqual([[7], true]);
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
        "  - { grapheme: ka, phonemes: [k, r, a] }", // r is not a symbol
        "  - { grapheme: a, phonemes: [k, a] }",
        "  - { grapheme: keu, phonemes: [k, 9] }",
        "  - { grapheme: ん, phonemes: [N] }",
        "  - { grapheme: kan, phonemes: [k, a, N] }", // N is not in the table
      ].join("\n"),
    });
    const seq = buildPhraseSequence([note("ka", 0, 24000), note("a", 24000, 48000), note("keu", 48000, 72000), note("ん", 72000, 96000), note("kan", 96000, 120000)], 48000, 86, vb);
    expect(seq.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["k", "a"], ["k", "9"], ["SP"], ["SP"]]);
    expect(seq.notePhonemes.map((n) => n.unrecognized)).toEqual([undefined, undefined, undefined, "ん", "kan"]);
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
    expect(geminate.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["SP"], []]);
    // A breath is held, as OpenUtau gives a "+" note to the lyric that it extends.
    const breath = buildPhraseSequence(["か", "br", "+", "+~"].map((w, i) => note(w, i * 24000, (i + 1) * 24000)), 48000, 86, noCl);
    expect(breath.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["AP"], [], []]);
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

  /** Runs a phrase on fake models that record what they are fed. `outputs` gives the value or values that a model returns. */
  const runPhrase = async (
    vb: Awaited<ReturnType<typeof load>>,
    models: Partial<Record<Exclude<keyof VoicebankSessions, "vb">, { inputs: string[]; outputs: Record<string, number | number[]> }>>,
    notes: RenderNote[],
    values: Partial<Record<keyof typeof PARAM, number>> = {},
  ) => {
    class Tensor {
      constructor(readonly type: string, readonly data: ArrayLike<number | bigint>, readonly dims: readonly number[]) {}
    }
    const fed: Record<string, Record<string, number[]>> = {};
    const all = { acoustic: { inputs: ["f0"], outputs: { mel: 0 } }, vocoder: { inputs: ["mel", "f0"], outputs: { waveform: 0 } }, ...models };
    const sessions = Object.fromEntries(
      Object.entries(all).map(([name, { inputs, outputs }]) => [
        name,
        {
          inputNames: inputs,
          async run(feeds: Record<string, Tensor>) {
            fed[name] = Object.fromEntries(Object.entries(feeds).map(([k, t]) => [k, Array.from(t.data, Number)]));
            const length = Object.values(feeds)[0].dims[1];
            return Object.fromEntries(
              Object.entries(outputs).map(([k, v]) => {
                const data = typeof v === "number" ? new Float32Array(length).fill(v) : Float32Array.from(v);
                return [k, new Tensor("float32", data, [1, data.length])];
              }),
            );
          },
        },
      ]),
    );
    const parameters = Object.entries(values).map(([k, v]) => ({ id: PARAM[k as keyof typeof PARAM], control_hz: 100, values: [v] }));
    const request = { sample_rate: 48000, length: notes.at(-1)!.end, notes, parameters, state: null };
    const rendered = await synthesizePhrase({ ort: { Tensor } } as unknown as WebGpuRuntime, { vb, ...sessions } as unknown as VoicebankSessions, request, {
      signal: new AbortController().signal,
      progress: () => {},
    });
    return { fed, phonemes: rendered.phonemes, audio: rendered.audio, lead: rendered.lead };
  };

  const cat = () =>
    load({
      "phonemes.txt": "SP\nAP\na\nk\ns\nt\ny\n",
      "dsdur/dsdict.yaml":
        "symbols:\n  - { symbol: a, type: vowel }\n  - { symbol: k, type: stop }\n  - { symbol: s, type: fricative }\n  - { symbol: t, type: stop }\n  - { symbol: y, type: semivowel }\n" +
        "entries:\n  - { grapheme: cat, phonemes: [k, a, t] }\n  - { grapheme: sat, phonemes: [s, a, t] }\n  - { grapheme: kya, phonemes: [k, y, a] }\n",
    });

  it("divides a note by the predicted durations, not evenly", async () => {
    const vb = await cat();
    const frameSec = 512 / 44100;
    const place = (notes: RenderNote[], frames: number[]) => {
      const seq = buildPhraseSequence(notes, 48000, vb.config.durFrameHz, vb);
      const { phonemes } = resolveTiming(notes, seq, alignPredictedDurations(seq, frames, vb.config.durFrameHz), 48000, vb.config.frameHz, notes.at(-1)!.end);
      return phonemes.map((p) => [p.phoneme, p.start / 48000, p.end / 48000] as const);
    };
    const expectPlaced = (actual: ReturnType<typeof place>, expected: [string, number, number][]) => {
      expect(actual.map((p) => p[0])).toEqual(expected.map((p) => p[0]));
      actual.forEach((p, i) => [1, 2].forEach((k) => expect(p[k]).toBeCloseTo(expected[i][k] as number, 4)));
    };
    // DiffSingerBasePhonemizer.ProcessPart: the consonant before the first note keeps 6 frames; [a t] fills 1 s as 95 : 5.
    expectPlaced(place([note("cat", 0, 48000)], [40, 6, 95, 5]), [
      ["k", -6 * frameSec, 0],
      ["a", 0, 0.95],
      ["t", 0.95, 1],
    ]);
    // Up to the next note, [a t s] is one word: 80 : 5 : 15.
    expectPlaced(place([note("cat", 0, 48000), note("sat", 48000, 72000)], [40, 6, 80, 5, 15, 30, 10]), [
      ["k", -6 * frameSec, 0],
      ["a", 0, 0.8],
      ["t", 0.8, 0.85],
      ["s", 0.85, 1],
      ["a", 1, 1.375],
      ["t", 1.375, 1.5],
    ]);
    // A glide starts the note, and takes its predicted share.
    expectPlaced(place([note("kya", 0, 48000)], [40, 6, 10, 90]), [
      ["k", -6 * frameSec, 0],
      ["y", 0, 0.1],
      ["a", 0.1, 1],
    ]);
    // After a rest, consonants keep their predicted length, as before the first note.
    const rested = place([note("cat", 0, 24000), note("sat", 28800, 52800)], [40, 6, 45, 5, 20, 4, 45, 5]);
    expect(rested[3][0]).toBe("s");
    expect(rested[3][1]).toBeCloseTo(0.6 - 4 * frameSec, 4);
    expect(rested[2][2]).toBeCloseTo(0.5, 4);

    const seq = buildPhraseSequence([note("cat", 0, 48000)], 48000, vb.config.durFrameHz, vb);
    // DurationsMsToFrames: 500 ms are 43.07 frames, and round(43.07 + 0.5) is 44; 1500 ms end at round(129.2 + 0.5) = 130.
    expect(Array.from(seq.wordDurFrames)).toEqual([44n, 86n]);
    expect([3, 4, 3.2, 3.7].map(endFrame)).toEqual([4, 4, 4, 4]); // halves go to the even number
    const timing = resolveTiming([note("cat", 0, 48000)], seq, alignPredictedDurations(seq, [40, 6.3, 95, 5], vb.config.durFrameHz), 48000, vb.config.frameHz, 48000);
    // Ends: SP 8, k 14.3, a 96.13, t 100.43, SP 108.43 frames. The notes: 14.3, 100.43 and 108.43.
    expect(Array.from(timing.tokenDurFrames)).toEqual([8n, 7n, 82n, 4n, 8n]);
    expect(Array.from(timing.noteDurFrames)).toEqual([15n, 86n, 8n]);
    // A note shorter than a frame does not move the next one.
    expect(place([note("cat", 0, 240), note("cat", 240, 48240)], [40, 6, 45, 5, 6, 95, 5])[4][1]).toBeCloseTo(0.005, 4);
    expect(() => alignPredictedDurations(seq, [1, 2], 86)).toThrow(/returned 2 durations for 4 phonemes/);
    // Without a duration model, the consonant at the end of a word is short too.
    expect(defaultTokenDurations(seq)[3]).toBeCloseTo(0.065);
  });

  it("keeps the order and the bounds of phonemes with offsets, in very short notes and in notes that start together", async () => {
    const vb = await cat();
    const shift = (n: RenderNote): RenderNote => ({ ...n, phonemes: [{ index: 1, offset: 9000 }, { index: 2, offset: -9000 }] });
    const phrases = [
      [shift(note("cat", 0, 48000)), shift(note("sat", 48000, 72000))],
      [note("cat", 0, 3), note("sat", 3, 6), note("kya", 6, 24000)],
      [note("cat", 0, 48000), note("sat", 0, 48000), note("kya", 48000, 72000)],
    ];
    for (const notes of phrases) {
      const seq = buildPhraseSequence(notes, 48000, vb.config.durFrameHz, vb);
      for (const frames of [seq.tokens.map(() => 7), seq.tokens.map(() => 0)]) {
        const t = resolveTiming(notes, seq, alignPredictedDurations(seq, frames, vb.config.durFrameHz), 48000, vb.config.frameHz, notes.at(-1)!.end);
        expect(t.phonemes.length).toBe(9 - (3 - notes.length) * 3);
        t.phonemes.forEach((p, i) => {
          expect(p.end).toBeGreaterThan(p.start);
          expect(p.base_end).toBeGreaterThan(p.base_start);
          expect(p.start).toBeGreaterThanOrEqual(-t.leadSamples);
          const next = t.phonemes[i + 1];
          if (next?.note === p.note) expect(next.start).toBeGreaterThanOrEqual(p.end);
        });
      }
    }
    // Together: the first note is filled by its own phonemes, although no time passes until the next note starts.
    const seq = buildPhraseSequence(phrases[2], 48000, vb.config.durFrameHz, vb);
    const t = resolveTiming(phrases[2], seq, alignPredictedDurations(seq, [40, 6, 95, 5, 5, 95, 5, 6, 10, 90], vb.config.durFrameHz), 48000, vb.config.frameHz, 72000);
    expect(t.phonemes[2].start).toBeCloseTo(0.95 * 48000, -1);

    // Without a duration model: the vowel still gets what the short consonant leaves, and the next onset does not move.
    const byDefault = (notes: RenderNote[]) => {
      const s = buildPhraseSequence(notes, 48000, vb.config.durFrameHz, vb);
      return resolveTiming(notes, s, defaultTokenDurations(s), 48000, vb.config.frameHz, notes.at(-1)!.end).phonemes;
    };
    // The word is [a t s], of which the note has [a t]: 1 - 2 * 0.065 to 0.065.
    expect(byDefault(phrases[2])[2].start).toBeCloseTo((0.87 / 0.935) * 48000, -1);
    expect(byDefault([note("cat", 0, 240), note("kya", 240, 48240)]).find((p) => p.phoneme === "y")!.base_start).toBe(240);
  });

  it("gives velocity to the acoustic model only", async () => {
    const vb = await cat();
    const models = {
      duration: { inputs: ["ph_midi"], outputs: { ph_dur_pred: [40, 6, 95, 5] } },
      acoustic: { inputs: ["f0", "velocity"], outputs: { mel: 0 } },
    };
    const normal = await runPhrase(vb, models, [note("cat", 0, 48000)]);
    const fast = await runPhrase(vb, models, [note("cat", 0, 48000)], { VELOCITY: 2 });
    expect(fast.phonemes).toEqual(normal.phonemes);
    expect([normal.fed.acoustic.velocity[0], fast.fed.acoustic.velocity[0]]).toEqual([1, 2]);
  });

  it("limits depth to max_depth instead of scaling it", async () => {
    const depth = async (cfg: string, inputs: string[], values: Parameters<typeof runPhrase>[3]) => {
      const vb = await load({ "dsconfig.yaml": `acoustic: acoustic.onnx\n${cfg}` });
      const { fed } = await runPhrase(vb, { acoustic: { inputs: ["f0", ...inputs], outputs: { mel: 0 } } }, [note("か", 0, 24000)], values);
      return [fed.acoustic.depth[0], fed.acoustic.speedup?.[0]];
    };
    // DiffSingerRenderer.Render: Math.Min(depth, maxDepth), or 1.0 without use_variable_depth.
    const flow = "use_continuous_acceleration: true\nuse_variable_depth: true\nmax_depth: 0.6\n";
    expect((await depth(flow, ["depth", "steps"], { DEPTH: 0.5 }))[0]).toBeCloseTo(0.5);
    expect((await depth(flow, ["depth", "steps"], {}))[0]).toBeCloseTo(0.6);
    expect((await depth("use_continuous_acceleration: true\nmax_depth: 0.6\n", ["depth", "steps"], { DEPTH: 0.5 }))[0]).toBe(1);
    // Diffusion: 500 / 20 = 25, and 600 / 7 = 85, which goes 7 times into 600.
    const diffusion = "use_shallow_diffusion: true\nmax_depth: 600\n";
    expect(await depth(diffusion, ["depth", "speedup"], { DEPTH: 0.5 })).toEqual([500, 25]);
    expect(await depth(diffusion, ["depth", "speedup"], { STEPS: 7 })).toEqual([595, 85]);
    // DsConfig leaves a missing max_depth at 0.
    expect((await depth("use_continuous_acceleration: true\nuse_variable_depth: true\n", ["depth", "steps"], {}))[0]).toBe(0);
    await expect(load({ "dsconfig.yaml": "acoustic: acoustic.onnx\nuse_variable_depth: true\nmax_depth: -1\n" })).rejects.toThrow(/max_depth/);
  });

  it("rejects a vocoder that reads the mel spectrogram in another way, and names the settings", async () => {
    const withVocoder = (vocoder: string, voicebank = "") =>
      load({
        "dsconfig.yaml": `acoustic: acoustic.onnx\n${voicebank}`,
        "dsvocoder/vocoder.yaml": `model: v.onnx\n${vocoder}`,
        "dsvocoder/v.onnx": model,
      });
    for (const setting of ["sample_rate: 48000", "hop_size: 256", "win_size: 1024", "fft_size: 1024", "num_mel_bins: 80", "mel_fmin: 0", "mel_fmax: 8000", "mel_scale: htk"]) {
      const [key, value] = setting.split(": ");
      await expect(withVocoder(setting)).rejects.toThrow(new RegExp(`does not fit.*${key} \\(vocoder ${value}, voicebank`));
      await expect(withVocoder("", setting)).rejects.toThrow(new RegExp(`does not fit.*${key} \\(vocoder .*, voicebank ${value}\\)`));
      await withVocoder(setting, setting);
    }
    await expect(withVocoder('hop_size: "256"')).rejects.toThrow(/hop_size \(vocoder 256/);
    // Only the base can be converted.
    expect((await withVocoder("mel_base: e", "mel_base: 10")).config.vocoderMelBase).toBe("e");
    await expect(withVocoder("mel_base: 2")).rejects.toThrow(/mel_base in dsvocoder\/vocoder.yaml/);
    await expect(withVocoder("mel_scale: bark")).rejects.toThrow(/mel_scale in dsvocoder\/vocoder.yaml/);
    await expect(withVocoder("num_mel_bins: 256", "num_mel_bins: 256")).rejects.toThrow(/between 1 and 255/);

    // The vocoder of the user is the one that counts, not the bundled one.
    const bad = { "dsvocoder/vocoder.yaml": "model: v.onnx\nhop_size: 256\n", "dsvocoder/v.onnx": model };
    const zip = (yaml: string) => makeZip([{ path: "vocoder.yaml", body: `model: x.onnx\n${yaml}` }, { path: "x.onnx", body: model }]);
    await load(bad, zip(""));
    await load(bad, new Blob([model]));
    const other = makeZip([{ path: "dsconfig.yaml", body: "model: x.onnx\nmel_base: 2\n" }, { path: "x.onnx", body: model }]);
    await expect(load({}, other)).rejects.toThrow(/mel_base in dsconfig.yaml/);
    await expect(load({}, zip("hop_size: 256\n"))).rejects.toThrow(/hop_size \(vocoder 256, voicebank 512\)/);
  });

  it("does not replace predictions that are missing", async () => {
    const vb = await load({});
    const notes = [note("か", 0, 24000)];
    const acoustic = { inputs: ["f0", "energy", "tension"], outputs: { mel: 0 } };
    await expect(runPhrase(vb, { acoustic }, notes)).rejects.toThrow(/needs energy, tension, but the voicebank has no variance model/);
    await expect(runPhrase(vb, { acoustic, variance: { inputs: ["pitch"], outputs: { energy_pred: -20 } } }, notes)).rejects.toThrow(/needs tension, but the variance model does not predict it/);
    const { fed } = await runPhrase(vb, { acoustic, variance: { inputs: ["pitch"], outputs: { energy_pred: -20, tension_pred: 1 } } }, notes);
    expect([fed.acoustic.energy[0], fed.acoustic.tension[0]]).toEqual([-20, 1]);
    await expect(runPhrase(vb, { pitch: { inputs: ["pitch"], outputs: { pitch_pred: [60] } } }, notes)).rejects.toThrow(/pitch model returned 1 frames/);
  });

  it("takes the output of the pitch model as absolute pitch, and adds the bend once", async () => {
    const vb = await load({});
    const bent: RenderNote = { ...note("か", 0, 48000), curves: [{ expression: EXPRESSION_PITCH, points: [[0, 2], [48000, 2]] }] };
    // DiffSingerPitch.Process uses the output as tones. 10 is a very low note, not a difference of 10 semitones.
    for (const tone of [10, 64]) {
      const { fed } = await runPhrase(vb, { pitch: { inputs: ["pitch", "retake"], outputs: { pitch_pred: tone } } }, [bent]);
      const f0 = fed.vocoder.f0;
      const hz = (midi: number) => 440 * 2 ** ((midi - 69) / 12);
      expect(f0[Math.floor(f0.length / 2)]).toBeCloseTo(hz(tone + 2), 2);
      expect(f0[0]).toBeCloseTo(hz(tone), 2); // before the note
      expect(new Set(fed.pitch.pitch)).toEqual(new Set([60]));
    }
  });

  const words = () =>
    load({
      "phonemes.txt": "SP\nAP\nh\ne\nl\no\nk\na\nt\ny\nbr\n",
      "dsdur/dsdict.yaml":
        "symbols:\n" +
        [..."eoa"].map((s) => `  - { symbol: ${s}, type: vowel }\n`).join("") +
        [..."hkt"].map((s) => `  - { symbol: ${s}, type: stop }\n`).join("") +
        "  - { symbol: l, type: stop }\n  - { symbol: y, type: semivowel }\n" +
        "entries:\n  - { grapheme: hello, phonemes: [h, e, l, o] }\n  - { grapheme: cat, phonemes: [k, a, t] }\n  - { grapheme: akya, phonemes: [a, k, y, a] }\n",
    });
  const row = (lyrics: string[], over: Record<number, object> = {}) => lyrics.map((w, i) => note(w, i * 24000, (i + 1) * 24000, { language: "en-US", ...over[i] }));

  it("spreads a word over its notes by syllables with +, and prolongs the vowel with +~, +*, ー and a melisma", async () => {
    const vb = await words();
    const sung = (notes: RenderNote[]) => buildPhraseSequence(notes, 48000, vb.config.durFrameHz, vb).notePhonemes.map((n) => n.phonemes.join(" "));
    // DiffSingerBasePhonemizer.ProcessWord. The consonants before the next vowel stay with the note before it.
    expect(sung(row(["hello", "+"]))).toEqual(["h e l", "o"]);
    expect(sung(row(["hello", "+~", "+", "+*"]))).toEqual(["h e l", "", "o", ""]);
    expect(sung(row(["hello", "_", "+", "ー"], { 1: { surface: "hello", reading: "hello", index: 1 } }))).toEqual(["h e l", "", "o", ""]);
    expect(sung(row(["akya", "+"]))).toEqual(["a k", "y a"]); // the glide starts the note
    expect(sung(row(["cat", "+", "hello", "cat"]))).toEqual(["k a t", "", "h e l o", "k a t"]);

    // The end of the word comes at the end of its last note, over the gap between them.
    const cat = [note("cat", 0, 21600, { language: "en" }), note("+", 24000, 48000), note("cat", 48000, 72000, { language: "en" })];
    const seq = buildPhraseSequence(cat, 48000, vb.config.durFrameHz, vb);
    expect(seq.tokens).toEqual(["SP", "k", "a", "t", "k", "a", "t"]);
    const t = resolveTiming(cat, seq, alignPredictedDurations(seq, [40, 6, 80, 10, 10, 95, 5], vb.config.durFrameHz), 48000, vb.config.frameHz, 72000);
    expect(t.phonemes.map((p) => [p.note, p.index, p.phoneme])).toEqual([[0, 0, "k"], [0, 1, "a"], [0, 2, "t"], [2, 0, "k"], [2, 1, "a"], [2, 2, "t"]]);
    expect([t.phonemes[2].start, t.phonemes[2].end, t.phonemes[3].end]).toEqual([38400, 43200, 48000]);
    expect(t.tokens).toEqual(["SP", "k", "a", "t", "k", "a", "t", "SP"]);
    expect(Array.from(t.noteRest)).toEqual([1, 0, 0, 0, 1]); // no rest within the word

    // A phrase that starts within a melisma sings the vowel of its lyric. A + without a word has nothing to sing.
    expect(sung(row(["cat"], { 0: { index: 1 } }))).toEqual(["a t"]);
    const alone = buildPhraseSequence(row(["+", "cat"]), 48000, 86, vb).notePhonemes;
    expect([alone[0].unrecognized, alone[1].phonemes]).toEqual(["+", ["k", "a", "t"]]);
    // Every note of a chord has the same lyric, which is sung once, up to the end of the last note that holds it.
    const en = { language: "en" };
    const chord = [note("hello", 0, 24000, en), note("hello", 0, 24000, en), note("+", 24000, 48000), note("+", 24000, 48000), note("+~", 48000, 60000), note("+~", 48000, 72000)];
    expect(sung(chord)).toEqual(["h e l", "", "o", "", "", ""]);
    const cs = buildPhraseSequence(chord, 48000, vb.config.durFrameHz, vb);
    const ct = resolveTiming(chord, cs, alignPredictedDurations(cs, [40, 6, 80, 20, 50], vb.config.durFrameHz), 48000, vb.config.frameHz, 72000);
    expect(ct.phonemes.map((p) => [p.phoneme, p.end])).toEqual([["h", 0], ["e", 19200], ["l", 24000], ["o", 72000]]);
    expect(Array.from(ct.noteRest)).toEqual([1, 0, 0, 0, 0, 1]);
    // The word does not go on at the same time, either.
    expect(sung([note("hello", 0, 24000, en), note("+", 0, 24000), note("+", 24000, 48000)])).toEqual(["h e l", "", "o"]);
    // Two words that start together each have the whole time of their notes.
    const both = [note("cat", 0, 48000, en), note("hello", 0, 24000, en), note("+~", 24000, 72000)];
    const bs = buildPhraseSequence(both, 48000, vb.config.durFrameHz, vb);
    const bt = resolveTiming(both, bs, alignPredictedDurations(bs, [40, 6, 90, 5, 5, 60, 10, 30], vb.config.durFrameHz), 48000, vb.config.frameHz, 72000);
    expect(bt.phonemes.filter((p) => p.phoneme === "t" || p.phoneme === "o").map((p) => p.end)).toEqual([48000, 72000]);

    const place = (notes: RenderNote[], frames: number[]) => {
      const s = buildPhraseSequence(notes, 48000, vb.config.durFrameHz, vb);
      return resolveTiming(notes, s, alignPredictedDurations(s, frames, vb.config.durFrameHz), 48000, vb.config.frameHz, notes.at(-1)!.end).phonemes;
    };
    // A chord lasts as long as its longest note, whichever that is, and leaves room for the consonant of the next word.
    const ends = (a: number, b: number) => place([note("cat", 0, a, en), note("cat", 0, b, en)], [40, 6, 95, 5]).at(-1)!.end;
    expect([ends(48000, 24000), ends(24000, 48000)]).toEqual([48000, 48000]);
    const last = place([note("cat", 0, 24000, en), note("cat", 0, 24000, en), note("cat", 24000, 48000, en)], [40, 6, 80, 10, 10, 95, 5])[2];
    expect([last.start, last.end]).toEqual([19200, 21600]);
    // The same for a chord that starts together with another word.
    const wide = place([note("cat", 0, 24000, en), note("cat", 0, 48000, en), note("hello", 0, 48000, en)], [40, 6, 90, 10, 5, 60, 10, 30]);
    expect([wide[2].phoneme, wide[2].base_start, wide[2].end]).toEqual(["t", 43200, 48000]);
    // Offsets on any note of the chord count. The first note goes before the others.
    const moved = (...offsets: number[][]) => place(offsets.map((o) => ({ ...note("cat", 0, 48000, en), phonemes: o.map((offset, i) => ({ index: i + 1, offset })) })), [40, 6, 95, 5]).map((p) => p.start - p.base_start);
    expect([moved([], [2400, 480]), moved([1200], [2400, 480])]).toEqual([[0, 2400, 480], [0, 1200, 480]]);
    // Those of a note that prolongs the word do not: it has no phonemes to move.
    const held = { ...note("+~", 24000, 48000), phonemes: [{ index: 1, offset: 2400 }] };
    expect(place([note("cat", 0, 24000, en), held], [40, 6, 95, 5]).every((p) => p.start === p.base_start)).toBe(true);
    // A lyric that another voice starts while the same one is held is not part of a chord.
    const voices = [note("か", 0, 24000), note("に", 0, 24000), note("に", 24000, 48000, { index: 1 }), note("に", 24000, 48000)];
    const kana = await load({ "phonemes.txt": "SP\nAP\na\ni\nk\nn\n" });
    expect(buildPhraseSequence(voices, 48000, 86, kana).notePhonemes.map((n) => n.phonemes.join(" "))).toEqual(["k a", "n i", "", "n i"]);
    // Nor do offsets on the held note move the word that another voice starts with it.
    const other = [note("に", 0, 24000), note("か", 24000, 48000), note("に", 24000, 48000, { index: 1 })].map((n, i) => ({ ...n, phonemes: i === 2 ? [{ index: 1, offset: 4800 }] : [] }));
    const os = buildPhraseSequence(other, 48000, 86, kana);
    expect(resolveTiming(other, os, defaultTokenDurations(os), 48000, 86, 48000).phonemes.every((p) => p.start === p.base_start)).toBe(true);
    expect(sung(row(["cat", "ー。"]))).toEqual(["k a t", ""]);
  });

  it("keeps a note with an unknown lyric silent, and names the lyric", async () => {
    const vb = await words();
    const sing = (text: string, language: string) => {
      const { phonemes, unrecognized } = buildPhraseSequence([note(text, 0, 24000, { language })], 48000, 86, vb).notePhonemes[0];
      return unrecognized === undefined ? phonemes.join(" ") : `?${unrecognized}`;
    };
    for (const [text, language] of [["愛", "ja-JP"], ["かx", "ja-JP"], ["hello2", "zh-CN"], ["hat", "zh-CN"], ["123", "en-US"], ["-", "en-US"], ["ー", "ja-JP"], ["!", "ja-JP"]])
      expect(sing(text, language)).toBe(`?${text}`);
    // These are known: a sign after the lyric, several kana, the rules for English, phonemes, silence, and no lyric.
    expect(["br、", "breath!", "AP。", "SP、", "R。", ".sil", "k♪"].map((w) => sing(w, "ja-JP"))).toEqual(["AP", "AP", "AP", "SP", "SP", "SP", "k"]);
    expect(["か♪", "かーけ", "か〜。"].map((w) => sing(w, "ja-JP"))).toEqual(["k a", "k a a k e", "k a"]);
    expect([sing("tat", "en-US"), sing("k a", "zh-CN"), sing("SP", "zh-CN"), sing("", "ja-JP")]).toEqual(["?tat", "k a", "SP", "a"]);

    // An apostrophe and a hyphen belong to a word. Other signs do not.
    const apostrophe = await load({ "phonemes.txt": "SP\nAP\na\nk\n", "dsdur/dsdict.yaml": "entries:\n  - { grapheme: k'a, phonemes: [k, a] }\n  - { grapheme: a-k, phonemes: [a, k] }\n" });
    const signs = buildPhraseSequence(["“k'a”~", "a-k…"].map((w, i) => note(w, i * 24000, (i + 1) * 24000, { language: "zh" })), 48000, 86, apostrophe);
    expect(signs.notePhonemes.map((n) => n.phonemes)).toEqual([["k", "a"], ["a", "k"]]);

    const { fed, phonemes } = await runPhrase(vb, { acoustic: { inputs: ["tokens", "f0"], outputs: { mel: 0 } } }, row(["cat", "zzz", "cat"]));
    expect(phonemes!.map((p) => p.phoneme)).toEqual(["k", "a", "t", "zzz", "k", "a", "t"]);
    expect(phonemes!.map((p) => p.unread)).toEqual([undefined, undefined, undefined, true, undefined, undefined, undefined]);
    // Offsets of such a note move nothing.
    const places = (offsets: { index: number; offset: number }[]) => {
      const moved = row(["cat", "zzz", "cat"]);
      moved[1].phonemes = offsets;
      const s = buildPhraseSequence(moved, 48000, 86, vb);
      return resolveTiming(moved, s, defaultTokenDurations(s), 48000, 86, 72000).phonemes;
    };
    expect(places([{ index: 0, offset: 4000 }, { index: 1, offset: -4000 }])).toEqual(places([]));
    expect(fed.acoustic.tokens[4]).toBe(0); // SP
    // PaddedNoteTimeline: silence is a rest, with the pitch of the nearest notes, and so is a note that prolongs it.
    const silent = row(["cat", "zzz", "+~", "cat"]);
    [60, 79, 81, 62].forEach((p, i) => (silent[i].pitch = p));
    const seq = buildPhraseSequence(silent, 48000, 86, vb);
    const t = resolveTiming(silent, seq, defaultTokenDurations(seq), 48000, 86, 96000);
    expect([Array.from(t.noteRest), Array.from(t.noteMidi)]).toEqual([[1, 0, 1, 1, 0, 1], [60, 60, 60, 62, 62, 62]]);
    expect(seq.notePhonemes.map((n) => n.unrecognized)).toEqual([undefined, "zzz", undefined, undefined]);
    const quiet = row(["cat", "br", "cat", "k", "cat"]); // a breath, and a consonant alone
    const qs = buildPhraseSequence(quiet, 48000, 86, vb);
    expect(Array.from(resolveTiming(quiet, qs, defaultTokenDurations(qs), 48000, 86, 120000).noteRest)).toEqual([1, 0, 1, 0, 1, 0, 1]);
  });

  it("scales the finished sound to the loudness of each note", async () => {
    const notes = row(["cat", "cat", "+~"]);
    [0.65, 0.35, 1].forEach((v, i) => (notes[i].velocity = v));
    const phonemes = [{ note: 0, start: -2400 }, { note: 1, start: 21600 }] as unknown as Parameters<typeof applyNoteLoudness>[2];
    const audio = new Float32Array(74400).fill(0.5);
    applyNoteLoudness(audio, notes, phonemes, 2400, 48000);
    const gain = (at: number) => audio[at + 2400] / 0.5;
    expect([gain(-2400), gain(21600), gain(21600 + 480), gain(21600 + 960), gain(47999), gain(48960), gain(71999)].map((g) => +g.toFixed(3))).toEqual([
      1, 1, 0.769, 0.538, 0.538, 1.538, 1.538,
    ]);
    let jump = 0;
    for (let i = 1; i < audio.length; i++) jump = Math.max(jump, Math.abs(audio[i] - audio[i - 1]));
    expect(jump).toBeLessThan(0.001);

    // A ramp that the next note interrupts goes on from where it is, and the order of the notes does not matter.
    const short = [note("a", 480, 24000), note("a", 0, 480)];
    [0.65, 1.3].forEach((v, i) => (short[i].velocity = v));
    const base = { ...note("a", -9600, 0), velocity: 0.65 };
    const ramped = new Float32Array(4800).fill(1);
    applyNoteLoudness(ramped, [base, ...short], [], 960, 48000);
    expect([ramped[960], ramped[1440], ramped[1920], ramped[2400]].map((g) => +g.toFixed(3))).toEqual([1, 1.5, 1.25, 1]);

    // From the first sample on, and nothing changes without marks.
    const vb = await words();
    const models = { vocoder: { inputs: ["mel", "f0"], outputs: { waveform: Array.from({ length: 60000 }, () => 0.5) } } };
    const sound = async (velocity: number) => (await runPhrase(vb, models, [{ ...notes[0], velocity }])).audio[0];
    const [normal, soft] = [await sound(0.65), await sound(0.325)];
    expect([normal[30000], soft[30000], soft[100] / normal[100]].map((x) => +x.toFixed(3))).toEqual([0.5, 0.25, 0.5]);
    // However far an offset goes, the sound stays within the limit of §31.16.
    const long = { ...models, vocoder: { inputs: ["mel", "f0"], outputs: { waveform: new Array(33 * 48000).fill(0.5) } } };
    const same = await load({ "dsconfig.yaml": "acoustic: acoustic.onnx\nsample_rate: 48000\n" }); // nothing to resample
    const far = await runPhrase(same, long, [{ ...note("a", 0, 48000), phonemes: [{ index: 1, offset: 1e9 }] }]);
    expect(far.audio[0].length).toBe(far.lead + 48000 + 30 * 48000);
    // The change comes with the note, whose place in the sound is after the lead. The noise stays as it is.
    const noisy = { ...models, acoustic: { inputs: ["f0", "noise", "gender"], outputs: { mel: 0 } } };
    const two = (velocity: number) => [{ ...note("a", 0, 24000), velocity: 0.65 }, { ...note("a", 24000, 48000), velocity }];
    const loud = await runPhrase(vb, noisy, two(1.3), { GENDER: 1 });
    const even = await runPhrase(vb, noisy, two(0.65), { GENDER: 1 });
    expect(loud.audio[0].findIndex((x, i) => Math.abs(x - even.audio[0][i]) > 1e-4) - 24000 - loud.lead).toBeLessThan(3);
    expect(loud.audio[0].findIndex((x, i) => Math.abs(x - even.audio[0][i]) > 1e-4)).toBeGreaterThanOrEqual(24000 + loud.lead);
    expect(loud.fed.acoustic.noise.every((x, i) => x === even.fed.acoustic.noise[i])).toBe(true);
    const reseeded = await runPhrase(vb, noisy, two(0.65), { GENDER: 1, SEED: 1 });
    expect(reseeded.fed.acoustic.noise).not.toEqual(even.fed.acoustic.noise);
    expect(loud.fed.acoustic.gender[0]).toBeLessThan(0); // GENC: positive shifts the formants down
  });
});

describe("models on the GPU", () => {
  class Tensor {
    constructor(readonly type: string, readonly data: Float32Array | BigInt64Array | Uint8Array, readonly dims: readonly number[]) {}
  }
  /** What each model takes and gives. A model file has its name as content. */
  const MODELS: Record<string, { inputs: string[]; give(feeds: Record<string, Tensor>): Record<string, number> }> = {
    "dsdur/linguistic.onnx": { inputs: ["tokens"], give: () => ({ encoder_out: 0 }) },
    "dsdur/dur.onnx": { inputs: ["encoder_out"], give: () => ({ ph_dur_pred: 10 }) },
    "dspitch/linguistic.onnx": { inputs: ["tokens", "ph_dur"], give: () => ({ encoder_out: 0 }) },
    "dspitch/pitch.onnx": { inputs: ["pitch", "expr"], give: () => ({ pitch_pred: 60 }) },
    "dsvariance/linguistic.onnx": { inputs: ["tokens", "ph_dur"], give: () => ({ encoder_out: 0 }) },
    "dsvariance/variance.onnx": { inputs: ["pitch"], give: () => ({ breathiness_pred: -20 }) },
    "acoustic.onnx": { inputs: ["f0", "breathiness"], give: ({ breathiness }) => ({ mel: Number(breathiness.data[0]) }) },
    "vocoder.onnx": { inputs: ["mel"], give: ({ mel }) => ({ waveform: Number(mel.data[0]) / 100 }) },
  };
  const ALL = Object.keys(MODELS);
  MODELS["other.onnx"] = { inputs: ["mel"], give: () => ({ waveform: 0.25 }) };

  const setUp = () => {
    const seen = { created: [] as string[], released: [] as string[], runs: [] as string[] };
    const gpu = { lost: false, lostSoon: false, onCreate: (_: string) => {}, onRun: (_: string) => {} };
    const runtime = {
      ort: { Tensor },
      get lost() {
        return gpu.lost;
      },
      async lostAfterError() {
        return (gpu.lost ||= gpu.lostSoon);
      },
      async createSession(bytes: Uint8Array) {
        const name = new TextDecoder().decode(bytes);
        gpu.onCreate(name);
        seen.created.push(name);
        return {
          name,
          inputNames: MODELS[name].inputs,
          async run(feeds: Record<string, Tensor>) {
            gpu.onRun(name);
            seen.runs.push(name);
            const length = Object.values(feeds)[0].dims[1];
            return Object.fromEntries(
              Object.entries(MODELS[name].give(feeds)).map(([k, v]) => [k, new Tensor("float32", new Float32Array(length).fill(v), [1, length])]),
            );
          },
        };
      },
      async releaseSessions(sessions: { name: string }[]) {
        gpu.lost = gpu.lostSoon = false;
        seen.released.push(...sessions.map((s) => s.name));
      },
    } as unknown as WebGpuRuntime;
    const zip = makeZip([
      { path: "dsconfig.yaml", body: "acoustic: acoustic.onnx\n" },
      { path: "phonemes.txt", body: "SP\nAP\na\nk\n" },
      ...["dsdur", "dspitch", "dsvariance"].map((dir) => ({ path: `${dir}/dsconfig.yaml`, body: `linguistic: linguistic.onnx\n${dir.slice(2)}: ${dir.slice(2)}.onnx\n` })),
      ...ALL.map((path) => ({ path, body: path })),
    ]);
    const renderer = createRenderer({ read: async () => new Uint8Array(), file: async (slot) => (slot === "vocoders" ? new Blob(["other.onnx"]) : zip) }, runtime);
    const render = (values: Partial<Record<keyof typeof PARAM, number>> = {}, { voicebank = "a.zip", vocoder = null as string | null, velocity = 0.65, stop = new AbortController() } = {}) =>
      renderer.render(
        {
          sample_rate: 48000,
          length: 48000,
          notes: [{ start: 0, end: 48000, pitch: 60, velocity, phonemes: [], curves: [] }],
          parameters: Object.entries(values).map(([k, v]) => ({ id: PARAM[k as keyof typeof PARAM], control_hz: 100, values: [v] })),
          state: { voicebank, vocoder },
        },
        { signal: stop.signal, progress: () => {} },
      );
    /** The models that ran since the last call. */
    const ran = () => seen.runs.splice(0);
    return { seen, gpu, render, ran };
  };

  it("runs only the models whose inputs changed", async () => {
    const { render, ran } = setUp();
    const first = await render();
    expect(ran()).toEqual(ALL);
    expect(await render()).toEqual(first);
    expect(ran()).toEqual([]);
    await render({ BREATHINESS: 0.5 });
    expect(ran()).toEqual(["acoustic.onnx", "vocoder.onnx"]);
    expect((await render({ BREATHINESS: 0.5 })).audio[0][10]).toBeCloseTo(-0.14, 5); // -20 dB and 0.5 of 12 dB, each time
    expect(ran()).toEqual([]); // nobody changed the kept results
    await render({}, { velocity: 1 }); // loudness changes only the finished sound
    expect(ran()).toEqual([]);
    await render({ PITCH_EXPR: 0.5 });
    expect(ran()).toEqual(["dspitch/pitch.onnx"]);
    expect(await render()).toEqual(first);
    // Models may make noise of their own, so another seed gives new results of all.
    ran();
    await render({ SEED: 1 });
    expect(ran()).toEqual(ALL);
  });

  it("uses the chosen vocoder, and the one of the voicebank without it", async () => {
    const { render } = setUp();
    const level = async (vocoder: string | null) => (await render({}, { vocoder })).audio[0][10];
    expect([await level(null), await level("other.onnx"), await level(null)].map((x) => +x.toFixed(4))).toEqual([-0.2, 0.25, -0.2]);
  });

  it("goes on with the models that a cancelled request has read, and releases those of another voicebank", async () => {
    const { seen, gpu, render } = setUp();
    const stop = new AbortController();
    gpu.onCreate = (name) => name === "dspitch/pitch.onnx" && stop.abort(new Error("not needed any more"));
    await expect(render({}, { stop })).rejects.toThrow("not needed any more");
    expect(seen.created).toEqual(ALL.slice(0, 4));
    await render();
    expect(seen.created).toEqual(ALL);
    expect(seen.released).toEqual([]);

    // Also those of a voicebank that was never complete.
    const again = new AbortController();
    gpu.onCreate = (name) => name === "dsdur/dur.onnx" && again.abort(new Error("not needed any more"));
    await expect(render({}, { voicebank: "b.zip", stop: again })).rejects.toThrow("not needed any more");
    expect(seen.released.splice(0)).toEqual(ALL);
    await render({}, { voicebank: "c.zip" });
    expect(seen.released).toEqual(ALL.slice(0, 2));
  });

  it("fails the phrase when the device is lost, and starts again for the next one", async () => {
    const { seen, gpu, render, ran } = setUp();
    const lose = (error: boolean) => (name: string) => {
      if (name !== "acoustic.onnx") return;
      gpu.lost = true;
      if (error) throw new Error("OrtRun() failed");
    };
    gpu.onRun = lose(true);
    await expect(render()).rejects.toThrow(/GPU device was lost/);
    gpu.onRun = () => {};
    const first = await render();
    expect(seen.released.splice(0)).toEqual(ALL);
    expect(seen.created).toEqual([...ALL, ...ALL]);

    // The news of the loss may come after the error.
    gpu.onRun = (name) => {
      if (name !== "acoustic.onnx") return;
      gpu.lostSoon = true;
      throw new Error("OrtRun() failed");
    };
    await expect(render({ BREATHINESS: 1 })).rejects.toThrow(/GPU device was lost/);
    // Without an error of the model.
    gpu.onRun = lose(false);
    await expect(render({ BREATHINESS: 1 })).rejects.toThrow(/GPU device was lost/);
    // While the models are read.
    gpu.onRun = () => {};
    gpu.onCreate = (name) => {
      if (name === "acoustic.onnx") gpu.lost = true;
      if (gpu.lost) throw new Error("no session");
    };
    await expect(render()).rejects.toThrow(/GPU device was lost/);
    // Between two phrases, no phrase fails.
    gpu.onCreate = () => {};
    expect(await render()).toEqual(first);
    gpu.lost = true;
    ran();
    expect(await render()).toEqual(first);
    expect(ran()).toEqual(ALL);

    // An error that has nothing to do with the device stays as it is, and the models stay.
    const made = seen.created.length;
    gpu.onRun = () => {
      throw new Error("bad input");
    };
    await expect(render({ PITCH_EXPR: 0.5 })).rejects.toThrow("bad input");
    gpu.onRun = () => {};
    await render({ PITCH_EXPR: 0.5 });
    expect(seen.created.length).toBe(made);
  });

  it("keeps results up to the limit, and lets go of the one that was not used for the longest time", async () => {
    let runs = 0;
    const model = { inputNames: [], run: async () => (runs++, { out: new Tensor("float32", new Float32Array(25), [25]) }) } as unknown as Model;
    const cache = new ResultCache(250);
    const again = async (id: string, data: Float32Array | BigInt64Array = new Float32Array(2), dims = [1, 2], name = "x") => {
      const before = runs;
      await cache.run(id, model, { [name]: new Tensor(data instanceof Float32Array ? "float32" : "int64", data, dims) } as never);
      expect(cache.bytes).toBeLessThanOrEqual(250);
      return runs === before;
    };
    expect([await again("a"), await again("b"), await again("a"), await again("c"), await again("a"), await again("b")]).toEqual([false, false, true, false, true, false]);
    // Everything about an input counts: values, shape, type and name. Only the part of a buffer that the tensor uses counts.
    const b = (...input: [data?: Float32Array | BigInt64Array, dims?: number[], name?: string]) => again("b", ...input);
    expect(await b(new Float32Array([0, 0, 9]).subarray(0, 2))).toBe(true);
    for (const other of [[new Float32Array([0, 1])], [undefined, [2, 1]], [new BigInt64Array(1)], [undefined, [1, 2], "y"]] as Parameters<typeof b>[]) {
      expect([await b(), await b(...other), await b()]).toEqual([true, false, true]);
    }
    // A result that is larger than the limit is not kept.
    const small = new ResultCache(99);
    await small.run("a", model, {});
    expect(small.bytes).toBe(0);
    // 64 MiB, if nothing else is said.
    const normal = new ResultCache();
    const large = { inputNames: [], run: async () => ({ out: new Tensor("uint8", new Uint8Array(24 << 20), [24 << 20]) }) } as unknown as Model;
    for (const id of ["a", "b", "c"]) await normal.run(id, large, {});
    expect(normal.bytes).toBe(48 << 20);
  });
});

it("says in Japanese and English that no voicebank is chosen (docs/specs §5.2)", async () => {
  const file = async (): Promise<Blob> => { throw new Error("no file is chosen"); };
  const renderer = createRenderer({ read: async () => new Uint8Array(), file }, { lost: false } as unknown as WebGpuRuntime);
  for (const state of [null, {}]) {
    const failed = renderer.render({ sample_rate: 48000, length: 480, notes: [], parameters: [], state } as unknown as RenderRequest, { signal: new AbortController().signal, progress: () => {} });
    await expect(failed).rejects.toThrow(/音源が選ばれていません.*No DiffSinger voicebank is selected/);
  }
});
