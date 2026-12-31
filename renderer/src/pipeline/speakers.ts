/** Speaker embeddings per token or frame, as OpenUtau DiffSingerSpeakerEmbedManager makes them. */
import type { DiffSingerState } from "../types.ts";
import { defaultSpeaker, speakerIndex, type LoadedVoicebank, type ModuleName } from "../voicebank.ts";

function speakersOf(vb: LoadedVoicebank, module: ModuleName) {
  const speakers = vb.speakers[module];
  if (!speakers || speakers.names.length === 0) {
    throw new Error(`The ${module} model needs a speaker, but its dsconfig.yaml has no speakers. Check the voicebank.`);
  }
  return speakers;
}

/** Index of a speaker that the user chose, or -1 where this model has none of that name.
 *  The menu offers file names, so letter case may differ. In the models that follow the acoustic one, a name with a folder
 *  also matches by its last part, as each model may keep its embeddings in another folder. */
function chosenIndex(vb: LoadedVoicebank, module: ModuleName, name: string): number {
  const { names } = speakersOf(vb, module);
  const lower = names.map((n) => n.toLowerCase());
  let index = speakerIndex(names, name);
  if (index < 0) index = speakerIndex(lower, name.toLowerCase());
  if (index < 0 && module !== "acoustic") index = speakerIndex(lower, name.toLowerCase().split(/[\\/]/).at(-1)!);
  // The acoustic model makes the voice, so another speaker there would be a wrong result without a message.
  if (index < 0 && module === "acoustic") {
    throw new Error(`Speaker "${name}" is not in this voicebank. Choose one of: ${names.join(", ")}.`);
  }
  return index;
}

function embeddingAt(vb: LoadedVoicebank, module: ModuleName, index: number): Float32Array {
  const { names, embeddings } = speakersOf(vb, module);
  const embedding = embeddings[index];
  if (!embedding) {
    throw new Error(
      `The embedding of speaker "${names[index]}" for the ${module} model is missing or too short. Check its .emb file in the voicebank.`,
    );
  }
  return embedding;
}

/** `length` embeddings, blended toward the second speaker by `mix` (0 to 1). */
export function speakerEmbeddingLane(
  vb: LoadedVoicebank,
  module: ModuleName,
  state: DiffSingerState | null,
  mix: Float32Array | number,
  length: number,
): Float32Array {
  const chosen = state?.speaker ? chosenIndex(vb, module, state.speaker) : -1;
  // Like OpenUtau, a suffix that matches no speaker means the first one.
  const firstIndex = chosen >= 0 ? chosen : Math.max(0, speakerIndex(speakersOf(vb, module).names, defaultSpeaker(vb.subbanks, module)));
  const first = embeddingAt(vb, module, firstIndex);
  const secondIndex = state?.speaker_b ? chosenIndex(vb, module, state.speaker_b) : -1;
  const second = secondIndex >= 0 ? embeddingAt(vb, module, secondIndex) : null;
  const dim = first.length;
  const out = new Float32Array(length * dim);
  for (let i = 0; i < length; i++) {
    const weight = second ? Math.min(1, Math.max(0, typeof mix === "number" ? mix : mix[Math.min(i, mix.length - 1)])) : 0;
    for (let d = 0; d < dim; d++) out[i * dim + d] = second ? first[d] * (1 - weight) + second[d] * weight : first[d];
  }
  return out;
}
