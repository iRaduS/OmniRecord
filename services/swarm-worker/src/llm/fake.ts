/**
 * Deterministic stand-in for a model, for tests, the dry run and the offline demo
 * (docs/contracts/llm-providers.md §2). It reads the same timeline text a real agent gets,
 * so its scores follow the footage: sharp, steady, on-beat edits with a strong opening score
 * higher. A per-persona lean, seeded by the system prompt, makes personas disagree in stable
 * directions; the candidate and the repeat seed the rest. Same request, same answer.
 */
import {
  CRAFT_CRITERIA,
  CRITERIA,
  DEFAULT_CRITERIA_WEIGHTS,
  type CraftCriterion,
  type Criterion,
  type EditorReview,
  type Verdict,
} from '@omnirecord/contracts';
import { clock } from '../perception/timeline';
import { readTimeline, type TimelineShot, type TimelineSignals } from './fake-signals';
import { ConcurrencyLimiter } from './limiter';
import { PERSONA_RULES_HEADING, SCHEMA_NAMES } from './schema-names';
import { LlmError, type LlmProvider, type LlmRequest, type LlmResult } from './types';

export interface FakeConfig {
  id: string;
  images: boolean;
  structuredOutput: 'native' | 'prompt';
  concurrency: number;
}

export function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const clamp100 = (x: number) => Math.min(100, Math.max(0, Math.round(x)));
const mean = (xs: number[]) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : 0);
const pick = <T>(rng: () => number, items: readonly T[]): T =>
  items[Math.floor(rng() * items.length) % items.length]!;

const LABEL_POINTS: Record<string, number> = {
  sharp: 1,
  steady: 1,
  'well-lit': 0.5,
  soft: -1,
  shaky: -1,
  dark: -1,
  'blown-out': -1,
};

function pictureOf(shot: TimelineShot): number {
  return clamp01((shot.labels.reduce((s, l) => s + (LABEL_POINTS[l] ?? 0), 0) + 2) / 4);
}

const energyOf = (shot: TimelineShot) => shot.visualEnergy ?? shot.music;

/** Signals in 0–1 that both fake roles score from. */
export function videoSignals(t: TimelineSignals) {
  const fan = t.shots.filter((s) => !s.generated);
  const shots = fan.length ? fan : t.shots;
  const first = t.shots[0];
  const meanLength = t.durationS / Math.max(1, t.shotCount);
  const known = (xs: (boolean | null)[]) => {
    const seen = xs.filter((x): x is boolean => x != null);
    return seen.length ? seen.filter(Boolean).length / seen.length : 0.5;
  };
  const picture = mean(shots.map(pictureOf));
  const energy = mean(t.shots.map(energyOf));
  const hookRaw = first ? 0.5 * energyOf(first) + 0.3 * first.music + 0.2 * pictureOf(first) : 0;
  const hook = clamp01(first && first.end - first.start > 4 ? hookRaw * 0.6 : hookRaw);
  const sync = t.cutsOnBeat;
  const sound = clamp01(1 - t.clippingRatio * 50);
  const artist = known(t.shots.map((s) => s.performer));
  const crowd = known(t.shots.map((s) => s.crowd));
  const peaks = Math.min(1, t.rises.length / 3);
  const pacing =
    meanLength < 1.5 ? meanLength / 1.5 : meanLength > 4 ? clamp01(1 - (meanLength - 4) / 6) : 1;
  const variety = t.distinctClips ? clamp01((1.5 * t.distinctClips) / t.shotCount) : 0.5;
  const quality =
    0.25 * picture + 0.2 * hook + 0.2 * sync + 0.15 * energy + 0.1 * sound + 0.1 * artist;
  return {
    picture,
    energy,
    hook,
    sync,
    sound,
    artist,
    crowd,
    pacing,
    variety,
    quality,
    emotion: 0.5 * peaks + 0.5 * energy,
    arc: 0.6 * peaks + 0.4 * energy,
  };
}
type Signals = ReturnType<typeof videoSignals>;

/** What each persona criterion reads from the video. */
function criterionSignal(k: Criterion, s: Signals): number {
  switch (k) {
    case 'hook':
      return s.hook;
    case 'energy':
      return 0.5 * s.energy + 0.5 * s.sync;
    case 'emotion':
      return s.emotion;
    case 'artist':
      return s.artist;
    case 'crowd':
      return s.crowd;
    case 'sound':
      return s.sound;
    case 'visual':
      return s.picture;
    case 'shareable':
      return s.quality;
  }
}

/** Personas care more about what their card talks about. */
const EMPHASIS: [RegExp, Criterion[]][] = [
  [/\b(sound|audio|mix|clipping|vocal)/i, ['sound']],
  [/\b(shaky|framing|framed|colou?r|steady|lights?)\b/i, ['visual']],
  [/\b(drop|floor|crowd|jumping)\b/i, ['crowd', 'energy']],
  [/\b(singalong|lyric|chorus|artist)\b/i, ['artist', 'emotion']],
  [/\b(first (three|3) seconds|scroll|fast)\b/i, ['hook']],
];

function personaLean(system: string): { generosity: number; emphasis: Record<Criterion, number> } {
  const rng = mulberry32(fnv1a(`persona\u0000${system}`));
  const emphasis = Object.fromEntries(CRITERIA.map((k) => [k, 0.7 + 0.6 * rng()])) as Record<
    Criterion,
    number
  >;
  const card = system.split(PERSONA_RULES_HEADING)[0] ?? '';
  for (const [pattern, keys] of EMPHASIS) {
    if (pattern.test(card)) for (const k of keys) emphasis[k] += 0.6;
  }
  return { generosity: (rng() - 0.5) * 16, emphasis };
}

function bestAndWorst(shots: TimelineShot[]): { best: TimelineShot; worst: TimelineShot } | null {
  if (!shots.length) return null;
  const value = (s: TimelineShot) => energyOf(s) + 0.3 * pictureOf(s);
  const best = shots.reduce((a, b) => (value(b) > value(a) ? b : a));
  const worst = shots.reduce((a, b) => (value(b) < value(a) ? b : a));
  return { best, worst };
}

const FEELINGS = [
  'chills when the crowd takes over',
  'the drop hits hard here',
  'everyone jumping at once',
  'goosebumps on this chorus',
  'the lights go crazy',
];
const GOOD_COMMENTS = [
  'shot {fav} at {t} is unreal, sending this to everyone',
  'need this whole set on repeat',
  'that moment at {t}. i was there and this is exactly it',
  'whoever edited this knew what they were doing',
];
const MID_COMMENTS = [
  'some great moments but it drags in places',
  'love {t} but the rest is kind of flat',
  'decent, wish it stayed on the stage more',
];
const BAD_COMMENTS = [
  'too shaky to watch, scrolled',
  'took too long to get going',
  'could not hear the song properly',
];
const PHRASES: Record<Criterion, { good: string; bad: string }> = {
  hook: { good: 'The opening grabs me straight away', bad: 'The opening is slow' },
  energy: { good: 'The pace keeps up with the music', bad: 'The pacing loses the energy' },
  emotion: { good: 'The big moments land', bad: 'Nothing gives me chills' },
  artist: { good: 'I see the artist when it matters', bad: 'I barely see the artist' },
  crowd: { good: 'It feels like being in the crowd', bad: 'It does not feel like being there' },
  sound: { good: 'The sound is clean', bad: 'The sound is rough' },
  visual: { good: 'The shots are sharp and steady', bad: 'Too many shaky or dark shots' },
  shareable: { good: 'I would send this to friends', bad: 'Not something I would share' },
};

export function fakeVerdict(system: string, user: string, seed: number): Verdict | null {
  const timeline = readTimeline(user);
  if (!timeline) return null;
  const rng = mulberry32(fnv1a(`${system}\u0000${user}\u0000${seed}`));
  const s = videoSignals(timeline);
  const lean = personaLean(system);
  const D = timeline.durationS;

  const criteria = Object.fromEntries(
    CRITERIA.map((k) => [
      k,
      clamp100(
        50 +
          70 * lean.emphasis[k] * (criterionSignal(k, s) - 0.5) +
          25 * (s.quality - 0.5) +
          lean.generosity +
          (rng() - 0.5) * 8,
      ),
    ]),
  ) as Record<Criterion, number>;

  const span = Number(/attention span is about ([\d.]+) seconds/.exec(system)?.[1] ?? 30);
  let watched: number;
  if (span <= 12 && s.hook < 0.5) {
    watched = Math.min(D, Math.max(1, Math.round(span * (0.2 + s.hook))));
  } else {
    const stay = 100 * s.quality + lean.generosity + (rng() - 0.5) * 20 + (span >= 30 ? 10 : 0);
    watched = stay >= 62 ? D : Math.round(D * Math.min(0.95, Math.max(0.05, stay / 90)));
  }
  const full = watched >= D;
  const seen = timeline.shots.filter((shot) => shot.start < watched);
  const picks = bestAndWorst(seen.length ? seen : timeline.shots);
  const fav = picks?.best.n ?? 1;
  const favT = clock(picks?.best.start ?? 0);
  const taste = CRITERIA.reduce((sum, k) => sum + DEFAULT_CRITERIA_WEIGHTS[k] * criteria[k], 0);
  const wouldShare = clamp100(criteria.shareable + (rng() - 0.5) * 16 - (full ? 0 : 12));
  const ranked = [...CRITERIA].sort((a, b) => criteria[b] - criteria[a]);
  const comments = taste >= 65 ? GOOD_COMMENTS : taste >= 45 ? MID_COMMENTS : BAD_COMMENTS;

  return {
    firstImpression:
      s.hook >= 0.6
        ? 'Something big happens right away and I stop scrolling.'
        : 'The first seconds are slow and I am not hooked yet.',
    moments: timeline.rises
      .filter((t) => t <= watched)
      .slice(0, 3)
      .map((t) => ({ t, feeling: pick(rng, FEELINGS) })),
    watchedUntilS: full ? D : watched,
    scrollReason: full
      ? 'none'
      : `It lost me around ${clock(watched)}, at shot ${picks?.worst.n ?? 1}.`,
    favoriteShot: fav,
    leastFavoriteShot: picks?.worst.n ?? 1,
    criteria,
    wouldShare,
    wouldComment: clamp100(0.8 * wouldShare + rng() * 15),
    comment: pick(rng, comments).replace('{fav}', String(fav)).replace('{t}', favT),
    why: `${PHRASES[ranked[0]!].good}. ${PHRASES[ranked.at(-1)!].bad}.`,
    overall: clamp100(taste + (rng() - 0.5) * 8),
  };
}

const CRAFT_NOTES: Record<CraftCriterion, string> = {
  hook: 'the opening takes too long to reach the stage',
  pacing: 'shot lengths fight the song in places',
  variety: 'the same clips come back too often',
  musicSync: 'many cuts miss the beat',
  picture: 'several shots are shaky, soft or dark',
  sound: 'the audio clips on the loud parts',
  arc: 'the edit has no clear build and peak',
  artistVisibility: 'the performer is hard to see at the key moments',
};

export function fakeEditorReview(system: string, user: string, seed: number): EditorReview | null {
  const timeline = readTimeline(user);
  if (!timeline) return null;
  const rng = mulberry32(fnv1a(`${system}\u0000${user}\u0000${seed}`));
  const s = videoSignals(timeline);
  const signal: Record<CraftCriterion, number> = {
    hook: s.hook,
    pacing: s.pacing,
    variety: s.variety,
    musicSync: s.sync,
    picture: s.picture,
    sound: s.sound,
    arc: s.arc,
    artistVisibility: s.artist,
  };
  const craft = Object.fromEntries(
    CRAFT_CRITERIA.map((k) => [k, clamp100(20 + 75 * signal[k] + (rng() - 0.5) * 6)]),
  ) as Record<CraftCriterion, number>;
  const weakest = [...CRAFT_CRITERIA].sort((a, b) => craft[a] - craft[b])[0]!;
  const best = bestAndWorst(timeline.shots)?.best;
  return {
    notes:
      `The strongest stretch is around shot ${best?.n ?? 1} (${clock(best?.start ?? 0)}). ` +
      `The main weakness: ${CRAFT_NOTES[weakest]}.`,
    craft,
  };
}

const FAKE_MOMENTS = ['intro', 'verse', 'singalong', 'drop', 'pyro', 'crowd surf'] as const;

/** Captions for every "SHOT n" heading of a vision request; stable for the same shots. */
export function fakePerception(user: string, seed: number) {
  const shots = [...user.matchAll(/SHOT (\d+),/g)].map((m) => Number(m[1]));
  return {
    shots: shots.map((n) => {
      const rng = mulberry32(fnv1a(`${n}:${seed}`));
      const performer = rng() > 0.4;
      return {
        n,
        whatHappens: performer
          ? 'The artist works the stage while the crowd jumps'
          : 'Hands and phones up in the crowd under the lights',
        view: pick(rng, ['front row, centre', 'middle of the floor', 'side of the stage']),
        performerVisible: performer,
        crowdVisible: true,
        moment: pick(rng, FAKE_MOMENTS),
        obstruction: rng() > 0.7 ? 'phone screens in the lower third' : 'none',
        onScreenText: 'none',
        visualEnergy: Math.floor(rng() * 11),
      };
    }),
  };
}

export class FakeProvider implements LlmProvider {
  readonly id: string;
  readonly capabilities: LlmProvider['capabilities'];
  private readonly limiter: ConcurrencyLimiter;

  constructor(config: FakeConfig) {
    this.id = config.id;
    this.capabilities = { images: config.images, structuredOutput: config.structuredOutput };
    this.limiter = new ConcurrencyLimiter(config.concurrency);
  }

  complete(request: LlmRequest): Promise<LlmResult> {
    return this.limiter.run(async () => {
      const user = request.content
        .filter((c) => c.type === 'text')
        .map((c) => c.text)
        .join('\n\n');
      const seed = request.seed ?? 0;
      const name = request.schema?.name;
      const value =
        name === SCHEMA_NAMES.verdict
          ? fakeVerdict(request.system, user, seed)
          : name === SCHEMA_NAMES.editorReview
            ? fakeEditorReview(request.system, user, seed)
            : name === SCHEMA_NAMES.perception
              ? fakePerception(user, seed)
              : undefined;
      if (value === undefined) {
        throw new LlmError(`the fake backend cannot answer schema "${name ?? 'none'}"`, {
          backendId: this.id,
          retryable: false,
        });
      }
      if (value === null) {
        throw new LlmError('the fake backend found no video bounds in the prompt', {
          backendId: this.id,
          retryable: false,
        });
      }
      const text = JSON.stringify(value);
      return {
        text,
        model: request.model ?? 'fake-1',
        backendId: this.id,
        usage: {
          inputTokens: Math.ceil((request.system.length + user.length) / 4),
          outputTokens: Math.ceil(text.length / 4),
        },
        latencyMs: 0,
      };
    });
  }
}
