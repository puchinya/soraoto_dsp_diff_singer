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
  seed?: number | null;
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
} as const;

export const EXPRESSION_PITCH = 1;
