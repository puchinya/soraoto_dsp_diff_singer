import { describe, expect, it } from "vitest";
import { deflateRawSync } from "node:zlib";
import { buildPhraseSequence, preparePhraseLanguages } from "./phonemizer/index.ts";
import { katakanaToHiragana, phonemizeJapaneseSyllable } from "./phonemizer/ja.ts";
import { buildBasePitchMidi, resamplePaddedCurve, sampleParamFrames, scaleOpenUtauGender } from "./pipeline/curves.ts";
import { legacySpeedupForSteps } from "./pipeline/synth.ts";
import { defaultTokenDurations, resolveTiming } from "./pipeline/timing.ts";
import { resampleAudio } from "./resample.ts";
import { DeterministicRng, hashSeed } from "./rng.ts";
import { EXPRESSION_PITCH, PARAM, type RenderNote } from "./types.ts";
import { loadVoicebank } from "./voicebank.ts";
import { requireWebGpu } from "./webgpu.ts";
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
    expect(vb.dictionary.get("さ")).toEqual(["s", "a"]);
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
          "  - { symbol: y, type: glide }",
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
          "  - { symbol: eh, type: vowel }",
          "  - { symbol: ow, type: vowel }",
          "  - { symbol: hh, type: fricative }",
          "  - { symbol: l, type: liquid }",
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
    expect(Array.from(seq.languageIds)).toEqual([0n, 3n, 3n, 3n, 3n, 3n, 0n]);
  });
});
