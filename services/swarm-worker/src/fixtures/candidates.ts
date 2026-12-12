/**
 * Three fixture candidates over the same 3-minute song, generated from a fixed seed: a strong
 * human-style edit, a naive beat-cut and a deliberately bad cut (the sanity set of
 * docs/SWARM.md §9). Index order is naive, bad, strong, so a correct ranking is not just the
 * input order. Fictional; shaped exactly like the analyzer's dossier and the vision output.
 */
import {
  CandidateDossierSchema,
  type CandidateDossier,
  type DossierShot,
  type ShotPerception,
  type ShotQualityLabel,
} from '@omnirecord/contracts';
import { mulberry32 } from '../llm/fake';
import { cutOnBeat, type CandidateAnalysis } from '../perception/timeline';

export type FixtureEdit = 'strong' | 'naive' | 'bad';

export interface FixtureCandidate {
  id: string;
  index: number;
  letter: string;
  edit: FixtureEdit;
  analysis: CandidateAnalysis;
}

const TEMPO_BPM = 124;
const BEAT_S = 60 / TEMPO_BPM;
const FIRST_BEAT_S = 0.48;
const RISES = [
  { t: 30.0, strength: 0.35 },
  { t: 47.5, strength: 0.83 },
  { t: 112.0, strength: 0.78 },
  { t: 150.2, strength: 0.91 },
];

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const r2 = (x: number) => Math.round(x * 100) / 100;

/** The song's energy shape and sections, shared by every candidate (one song per event). */
function section(t: number): { name: string; energy: number } {
  const ramp = (a: number, b: number, from: number, to: number) =>
    from + ((to - from) * (t - a)) / (b - a);
  if (t < 12) return { name: 'intro', energy: ramp(0, 12, 0.25, 0.45) };
  if (t < 40) return { name: 'verse', energy: 0.5 };
  if (t < 47.5) return { name: 'build', energy: ramp(40, 47.5, 0.55, 0.78) };
  if (t < 75) return { name: 'chorus', energy: 0.95 };
  if (t < 100) return { name: 'second verse', energy: 0.52 };
  if (t < 112) return { name: 'build', energy: ramp(100, 112, 0.55, 0.8) };
  if (t < 140) return { name: 'chorus', energy: 0.96 };
  if (t < 150) return { name: 'bridge', energy: 0.45 };
  if (t < 175) return { name: 'final chorus', energy: 1 };
  return { name: 'outro', energy: ramp(175, 185, 0.4, 0.15) };
}

function uuid(rng: () => number): string {
  const hex = Array.from({ length: 32 }, () => Math.floor(rng() * 16).toString(16)).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-4${hex.slice(13, 16)}-8${hex.slice(17, 20)}-${hex.slice(20)}`;
}

interface EditStyle {
  durationS: number;
  clipPool: number;
  clipping: number;
  /** Shot lengths, in beats when onBeat, else in seconds. */
  nextLength: (rng: () => number, energy: number) => number;
  onBeat: boolean;
  first: { length: number; labels: ShotQualityLabel[]; performer: boolean; energy: number };
  labels: (rng: () => number) => ShotQualityLabel[];
  performerChance: (sectionName: string) => number;
  obstructionChance: number;
  bridges: number[];
}

const pickLabels =
  (table: [number, ShotQualityLabel[]][]) =>
  (rng: () => number): ShotQualityLabel[] => {
    let x = rng();
    for (const [p, labels] of table) {
      if (x < p) return labels;
      x -= p;
    }
    return table.at(-1)![1];
  };

const STYLES: Record<FixtureEdit, EditStyle> = {
  strong: {
    durationS: 181.2,
    clipPool: 44,
    clipping: 0.001,
    onBeat: true,
    nextLength: (rng, energy) =>
      energy > 0.8 ? [2, 4, 4][Math.floor(rng() * 3)]! : [4, 6, 8][Math.floor(rng() * 3)]!,
    first: { length: 4, labels: ['sharp', 'steady'], performer: true, energy: 8 },
    labels: pickLabels([
      [0.6, ['sharp', 'steady']],
      [0.15, ['sharp']],
      [0.15, ['well-lit']],
      [0.1, ['shaky']],
    ]),
    performerChance: (s) => (s.includes('chorus') ? 0.75 : 0.55),
    obstructionChance: 0.1,
    bridges: [47.5, 112],
  },
  naive: {
    durationS: 179.6,
    clipPool: 34,
    clipping: 0.003,
    onBeat: true,
    nextLength: () => 8,
    first: { length: 8, labels: ['dark'], performer: false, energy: 3 },
    labels: pickLabels([
      [0.3, ['sharp', 'steady']],
      [0.25, []],
      [0.2, ['shaky']],
      [0.15, ['dark']],
      [0.1, ['soft']],
    ]),
    performerChance: () => 0.4,
    obstructionChance: 0.2,
    bridges: [],
  },
  bad: {
    durationS: 183,
    clipPool: 16,
    clipping: 0.02,
    onBeat: false,
    nextLength: (rng) => 0.6 + rng() * 8,
    first: { length: 7.5, labels: ['dark', 'shaky'], performer: false, energy: 2 },
    labels: pickLabels([
      [0.35, ['shaky']],
      [0.2, ['dark', 'shaky']],
      [0.15, ['blown-out']],
      [0.15, ['soft']],
      [0.15, ['sharp']],
    ]),
    performerChance: () => 0.25,
    obstructionChance: 0.35,
    bridges: [],
  },
};

const VIEWS = [
  'front of the floor, centre',
  'mid-crowd, slightly left',
  'back of the floor, high',
  'front row, right',
  'side of the stage',
];

function describe(performer: boolean, crowd: boolean, moment: string, generated: boolean): string {
  if (generated) return 'A generated light sweep bridges two angles of the stage';
  if (performer && crowd) return `The artist leads the ${moment} while the crowd sings along`;
  if (performer) return `Close on the artist singing the ${moment}`;
  if (crowd) return `The crowd jumping under the lights during the ${moment}`;
  return 'Stage lights sweep over an empty corner of the stage';
}

const qualityOf = (labels: ShotQualityLabel[], rng: () => number) => ({
  sharpness: r2(
    labels.includes('sharp')
      ? 0.8 + rng() * 0.2
      : labels.includes('soft')
        ? rng() * 0.3
        : 0.4 + rng() * 0.3,
  ),
  exposure: r2(
    labels.includes('dark')
      ? rng() * 0.25
      : labels.includes('blown-out')
        ? 0.85 + rng() * 0.15
        : 0.45 + rng() * 0.25,
  ),
  blownHighlights: r2(labels.includes('blown-out') ? 0.3 + rng() * 0.3 : rng() * 0.08),
  shake: r2(
    labels.includes('shaky')
      ? 0.6 + rng() * 0.4
      : labels.includes('steady')
        ? rng() * 0.15
        : 0.2 + rng() * 0.25,
  ),
  vertical: true,
  labels,
});

function buildCandidate(edit: FixtureEdit, seed: number): CandidateAnalysis {
  const style = STYLES[edit];
  const rng = mulberry32(seed);
  const D = style.durationS;
  const beatsS: number[] = [];
  for (let t = FIRST_BEAT_S; t < D; t += BEAT_S) beatsS.push(r2(t));
  const energyRaw = Array.from({ length: Math.ceil(D * 2) }, (_, i) =>
    clamp01(section(i * 0.5 + 0.25).energy + (rng() - 0.5) * 0.06),
  );
  const peak = Math.max(...energyRaw);
  const energyHalfSec = energyRaw.map((e) => r2(e / peak));
  const clips = Array.from({ length: style.clipPool }, () => uuid(rng));

  // Cut points.
  const cuts: { at: number; generated: boolean }[] = [{ at: 0, generated: false }];
  let beat = style.first.length;
  let t = style.onBeat ? FIRST_BEAT_S + beat * BEAT_S : style.first.length;
  const bridges = [...style.bridges];
  while (t < D - 1.5) {
    const isBridge = bridges.length > 0 && t >= bridges[0]! - 1;
    if (isBridge) bridges.shift();
    cuts.push({ at: r2(t), generated: isBridge });
    if (style.onBeat) {
      beat += isBridge ? 2 : style.nextLength(rng, section(t).energy);
      t = FIRST_BEAT_S + beat * BEAT_S;
    } else {
      t += style.nextLength(rng, section(t).energy) + 0.2;
    }
  }

  const shots: DossierShot[] = [];
  const perception: ShotPerception[] = [];
  cuts.forEach((cut, i) => {
    const start = cut.at;
    const end = i + 1 < cuts.length ? cuts[i + 1]!.at : D;
    const n = i + 1;
    const mid = section((start + end) / 2);
    const labels = n === 1 ? style.first.labels : cut.generated ? [] : style.labels(rng);
    const performer =
      n === 1 ? style.first.performer : !cut.generated && rng() < style.performerChance(mid.name);
    const crowd = n === 1 ? true : !cut.generated && rng() < 0.65;
    const picture = clamp01(
      (labels.reduce(
        (s, l) => s + (['sharp', 'steady'].includes(l) ? 1 : l === 'well-lit' ? 0.5 : -1),
        0,
      ) +
        2) /
        4,
    );
    shots.push({
      n,
      start,
      end: r2(end),
      clipId: cut.generated ? null : clips[Math.floor(rng() * clips.length)]!,
      kind: cut.generated ? 'generated' : 'fan',
      quality: qualityOf(labels, rng),
      frames: [`frames/${n}-1.jpg`],
    });
    perception.push({
      n,
      whatHappens:
        n === 1 && style.first.performer
          ? 'Stage lights come on as the artist walks out'
          : n === 1
            ? 'A dark wide shot of the hall before anything happens'
            : describe(performer, crowd, mid.name, cut.generated),
      view: cut.generated ? 'generated' : VIEWS[Math.floor(rng() * VIEWS.length)]!,
      performerVisible: performer,
      crowdVisible: crowd,
      moment: mid.name,
      obstruction:
        !cut.generated && rng() < style.obstructionChance
          ? 'phone screens in the lower third'
          : 'none',
      onScreenText: 'none',
      visualEnergy:
        n === 1
          ? style.first.energy
          : Math.round(10 * clamp01(0.6 * mid.energy + 0.4 * picture + (rng() - 0.5) * 0.1)),
    });
  });

  const cutTimes = shots.slice(1).map((s) => s.start);
  const used = new Set(shots.map((s) => s.clipId).filter(Boolean));
  const dossier: CandidateDossier = CandidateDossierSchema.parse({
    durationS: D,
    width: 1080,
    height: 1920,
    fps: 30,
    shots,
    audio: {
      lufs: edit === 'bad' ? -7.2 : -9.8,
      clippingRatio: style.clipping,
      energyHalfSec,
      tempoBpm: TEMPO_BPM,
      beatsS,
      rises: RISES.filter((r) => r.t < D),
      cutsOnBeat: r2(
        cutTimes.filter((c) => cutOnBeat(c, beatsS)).length / Math.max(1, cutTimes.length),
      ),
    },
    contributors: { distinctClips: used.size, distinctSubmissions: Math.round(used.size * 0.8) },
  });
  return { dossier, perception };
}

const SPECS: { edit: FixtureEdit; id: string; seed: number }[] = [
  { edit: 'naive', id: '6b1f0c52-3d1e-4c8a-9f10-2a7c4e9b0a01', seed: 101 },
  { edit: 'bad', id: '6b1f0c52-3d1e-4c8a-9f10-2a7c4e9b0a02', seed: 202 },
  { edit: 'strong', id: '6b1f0c52-3d1e-4c8a-9f10-2a7c4e9b0a03', seed: 303 },
];

export function fixtureCandidates(): FixtureCandidate[] {
  return SPECS.map((spec, index) => ({
    id: spec.id,
    index,
    letter: String.fromCharCode(65 + index),
    edit: spec.edit,
    analysis: buildCandidate(spec.edit, spec.seed),
  }));
}
