// Scene order and timing. Each scene lasts as long as its narration plus some air, and the visuals
// inside a scene sync to the moment a word is spoken (public/audio/manifest.json, from scripts/eleven.mjs).
import manifest from '../public/audio/manifest.json';
import script from '../script.json';

export const FPS = 30;
/** Frames between a scene's start and its narration. */
export const LEAD = 16;
/** Frames the next scene's entrance overlaps this one's end. */
export const OVERLAP = 14;

export type Word = { w: string; s: number; e: number };
type SceneAudio = { file: string | null; duration: number; words: Word[] };
type Manifest = {
  scenes: Record<string, SceneAudio>;
  music?: { file: string; duration: number };
  sfx?: Record<string, string>;
};
export const MANIFEST = manifest as unknown as Manifest;

/** Extra seconds after the narration, so a scene's last beat can land. */
const TAIL: Record<string, number> = {
  open: 1.2,
  problem: 0.9,
  reveal: 1.4,
  event: 0.9,
  fan: 1.2,
  live: 1.0,
  personas: 0.9,
  omnimix: 1.1,
  swarm: 1.0,
  feo: 1.0,
  pick: 1.8,
  moat: 1.2,
  close: 3.2,
};

export type SceneId =
  | 'open'
  | 'problem'
  | 'reveal'
  | 'event'
  | 'fan'
  | 'live'
  | 'personas'
  | 'omnimix'
  | 'swarm'
  | 'feo'
  | 'pick'
  | 'moat'
  | 'close';

export type Scene = {
  id: SceneId;
  from: number;
  durationInFrames: number;
  vo: string | null;
  voDuration: number;
  words: Word[];
};

let cursor = 0;
export const SCENES: Scene[] = script.scenes.map((sc, i) => {
  const a = MANIFEST.scenes[sc.id];
  if (!a) throw new Error(`No timing for scene ${sc.id}: run node scripts/eleven.mjs estimate`);
  const durationInFrames = LEAD + Math.ceil((a.duration + (TAIL[sc.id] ?? 1)) * FPS);
  const scene: Scene = {
    id: sc.id as SceneId,
    from: i === 0 ? 0 : cursor - OVERLAP,
    durationInFrames,
    vo: a.file,
    voDuration: a.duration,
    words: a.words,
  };
  cursor = scene.from + durationInFrames;
  return scene;
});
export const TOTAL = cursor;

export const sceneById = (id: SceneId): Scene => {
  const s = SCENES.find((x) => x.id === id);
  if (!s) throw new Error(`Unknown scene ${id}`);
  return s;
};

const norm = (w: string) => w.toLowerCase().replace(/[^a-z0-9'-]/g, '').replace(/’/g, "'");

/**
 * The frame, inside the scene, at which a phrase starts being spoken. `nth` picks a later occurrence.
 * `offset` shifts it in frames. A phrase that isn't in the script falls back to 0 and logs.
 */
export function at(id: SceneId, phrase: string, offset = 0, nth = 0): number {
  const { words } = sceneById(id);
  const want = phrase.split(/\s+/).map(norm);
  let seen = 0;
  for (let i = 0; i <= words.length - want.length; i++) {
    if (want.every((t, j) => norm(words[i + j]!.w) === t)) {
      if (seen === nth) return LEAD + Math.round(words[i]!.s * FPS) + offset;
      seen++;
    }
  }
  console.warn(`"${phrase}" not found in scene ${id}`);
  return offset;
}

/** The frames at which each of `n` consecutive words, starting at `phrase`, is spoken. */
export function timesFrom(id: SceneId, phrase: string, n: number, offset = 0): number[] {
  const { words } = sceneById(id);
  const want = phrase.split(/\s+/).map(norm);
  for (let i = 0; i <= words.length - want.length; i++) {
    if (want.every((t, j) => norm(words[i + j]!.w) === t)) {
      return Array.from({ length: n }, (_, k) => LEAD + Math.round((words[i + k]?.s ?? words[words.length - 1]!.e) * FPS) + offset);
    }
  }
  console.warn(`"${phrase}" not found in scene ${id}`);
  return Array.from({ length: n }, (_, k) => offset + k * 4);
}

/** The frame at which a phrase has finished being spoken. */
export function after(id: SceneId, phrase: string, offset = 0): number {
  const { words } = sceneById(id);
  const want = phrase.split(/\s+/).map(norm);
  for (let i = 0; i <= words.length - want.length; i++) {
    if (want.every((t, j) => norm(words[i + j]!.w) === t)) {
      return LEAD + Math.round(words[i + want.length - 1]!.e * FPS) + offset;
    }
  }
  console.warn(`"${phrase}" not found in scene ${id}`);
  return offset;
}

/** The frame at which the scene's narration ends. */
export const voEnd = (id: SceneId) => LEAD + Math.round(sceneById(id).voDuration * FPS);
