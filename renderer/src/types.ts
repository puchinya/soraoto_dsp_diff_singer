/** §31.16 host interface passed to create(host) in renderer/main.js. */
export interface RendererHost {
  read(path: string): Promise<Uint8Array>;
  file(slot: string, name: string): Promise<Blob>;
}

export interface RenderLyric {
  surface: string;
  reading: string;
  language: string;
  index: number;
  count: number;
  word_after: boolean;
  phrase_start: boolean;
  phrase_end: boolean;
}

export interface RenderNote {
  start: number;
  end: number;
  pitch: number;
  velocity: number;
  lyric?: RenderLyric;
  phonemes: { index: number; offset: number }[];
  curves: { expression: number; points: [at: number, value: number][] }[];
}

export interface RenderParameterLane {
  id: number;
  control_hz: number;
  values: number[];
}

export interface DiffSingerState {
  voicebank?: string | null;
  vocoder?: string | null;
  speaker?: string | null;
  speaker_b?: string | null;
}

export interface RenderRequest {
  sample_rate: number;
  length: number;
  notes: RenderNote[];
  parameters: RenderParameterLane[];
  state: DiffSingerState | null;
}

export interface Phoneme {
  note: number;
  index: number;
  phoneme: string;
  start: number;
  end: number;
  base_start: number;
  base_end: number;
  /** The lyric could not be read: `phoneme` is its reading, and the note is silent (§31.16). */
  unread?: true;
}

export interface Rendered {
  audio: Float32Array[];
  lead: number;
  phonemes?: Phoneme[];
}

export interface RenderTools {
  signal: AbortSignal;
  progress(share: number): void;
}

/** Parameter IDs matching descriptor.json. */
export const PARAM = {
  LEVEL: 1,
  GENDER: 2,
  VELOCITY: 3,
  BREATHINESS: 4,
  TENSION: 5,
  ENERGY: 6,
  VOICING: 7,
  STEPS: 8,
  DEPTH: 9,
  LANGUAGE: 10,
  PITCH_STEPS: 11,
  VARIANCE_STEPS: 12,
  PITCH_EXPR: 13,
  TONE_SHIFT: 14,
  SPEAKER_MIX: 15,
  SEED: 16,
} as const;

/** Language enum values matching descriptor.json parameter 10 order. */
export const LANGUAGE_ENUM = [
  "auto",
  "ja",
  "en",
  "zh",
  "ko",
  "es",
  "fr",
  "de",
  "it",
  "pt",
  "ru",
  "ar",
  "th",
  "vi",
] as const;

export const EXPRESSION_PITCH = 1;
