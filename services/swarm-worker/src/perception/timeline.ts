/**
 * Renders a candidate's analysis into the compact timeline text that the editor and the
 * persona agents "watch" (docs/SWARM.md §3). Deterministic: same analysis, same text.
 * Never includes clip ids, contributor names or anything OmniMix-specific.
 */
import type { CandidateDossier, DossierShot, ShotPerception } from '@omnirecord/contracts';
import { cleanLine } from '../privacy';

/** What the swarm knows about one candidate before any agent runs. */
export interface CandidateAnalysis {
  dossier: CandidateDossier;
  /** From swarm.perceive; shots without one render without a caption. */
  perception?: ShotPerception[];
}

export interface TimelineOptions {
  /** Personas always see "A", so a letter can't bias them. */
  label?: string;
}

const BLOCKS = '▁▂▃▄▅▆▇█';
/** A cut within this many seconds of a beat counts as on the beat. */
export const BEAT_TOLERANCE_S = 0.1;
/** Rises weaker than this are not worth naming. */
export const RISE_MIN_STRENGTH = 0.5;
export const MAX_RISES = 6;

export function energyBlock(energy: number): string {
  const i = Math.min(BLOCKS.length - 1, Math.max(0, Math.floor(energy * BLOCKS.length)));
  return BLOCKS[i]!;
}

/** m:ss, seconds floored. */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

/** Mean of the half-second energy windows that start inside [start, end). */
export function meanEnergy(energyHalfSec: readonly number[], start: number, end: number): number {
  const from = Math.max(0, Math.floor(start * 2));
  const to = Math.min(energyHalfSec.length, Math.max(from + 1, Math.ceil(end * 2)));
  const window = energyHalfSec.slice(from, to);
  return window.length ? window.reduce((s, e) => s + e, 0) / window.length : 0;
}

export function energyPer10s(energyHalfSec: readonly number[]): string {
  let out = '';
  for (let i = 0; i < energyHalfSec.length; i += 20) {
    const chunk = energyHalfSec.slice(i, i + 20);
    out += energyBlock(chunk.reduce((s, e) => s + e, 0) / chunk.length);
  }
  return out;
}

export function cutOnBeat(cutAt: number, beatsS: readonly number[]): boolean {
  return beatsS.some((b) => Math.abs(b - cutAt) <= BEAT_TOLERANCE_S);
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

function header(dossier: CandidateDossier, label: string): string[] {
  const { shots, audio, contributors } = dossier;
  const generated = shots.filter((s) => s.kind === 'generated').length;
  const source =
    contributors.distinctClips > 0 ? ` from ${plural(contributors.distinctClips, 'fan clip')}` : '';
  const bridges = generated > 0 ? `; ${plural(generated, 'generated transition')}` : '';
  const shape = dossier.height > dossier.width ? 'Vertical video' : 'Horizontal video';
  const rises = audio.rises
    .filter((r) => r.strength >= RISE_MIN_STRENGTH)
    .sort((a, b) => b.strength - a.strength || a.t - b.t)
    .slice(0, MAX_RISES)
    .sort((a, b) => a.t - b.t)
    .map((r) => clock(r.t));
  const clipping =
    audio.clippingRatio > 0
      ? `clipping on ${(audio.clippingRatio * 100).toFixed(1)}% of samples`
      : 'no clipping';
  return [
    `VIDEO ${label} (${clock(dossier.durationS)}, ${plural(shots.length, 'shot')}${source}${bridges})`,
    `Format: ${shape}, fan-filmed concert clips edited together over the song.`,
    `Music energy per 10s: ${energyPer10s(audio.energyHalfSec)}` +
      (audio.tempoBpm ? `   tempo ~${Math.round(audio.tempoBpm)} BPM` : ''),
    `Big energy rises at: ${rises.length ? rises.join(', ') : 'none'}   ` +
      `Cuts on the beat: ${Math.round(audio.cutsOnBeat * 100)}%`,
    `Sound: ${audio.lufs.toFixed(1)} LUFS, ${clipping}`,
  ];
}

function shotLines(
  shot: DossierShot,
  dossier: CandidateDossier,
  seen: ShotPerception | undefined,
): string[] {
  const notes = [`${(shot.end - shot.start).toFixed(1)}s`];
  if (shot.kind === 'generated') notes.push('generated transition');
  if (shot.quality.labels.length) notes.push(shot.quality.labels.join(', '));
  if (shot.n > 1 && cutOnBeat(shot.start, dossier.audio.beatsS)) notes.push('cut on the beat');
  notes.push(`music ${energyBlock(meanEnergy(dossier.audio.energyHalfSec, shot.start, shot.end))}`);
  const lines = [
    `[${clock(shot.start)}-${clock(Math.round(shot.end))}] SHOT ${shot.n} (${notes.join('; ')})`,
  ];
  if (!seen) return lines;
  const shows =
    [seen.performerVisible && 'performer', seen.crowdVisible && 'crowd']
      .filter(Boolean)
      .join(', ') || 'no performer or crowd';
  const details = [
    `view: ${cleanLine(seen.view, 80) || 'unclear'}`,
    `shows: ${shows}`,
    `moment: ${cleanLine(seen.moment, 60) || 'unclear'}`,
    `visual energy ${seen.visualEnergy}/10`,
  ];
  const obstruction = cleanLine(seen.obstruction, 80);
  if (obstruction && obstruction.toLowerCase() !== 'none')
    details.push(`obstruction: ${obstruction}`);
  const text = cleanLine(seen.onScreenText, 80);
  if (text && text.toLowerCase() !== 'none') details.push(`on-screen text: "${text}"`);
  lines.push(`   ${cleanLine(seen.whatHappens, 200)}`, `   ${details.join('; ')}`);
  return lines;
}

export function renderTimeline(analysis: CandidateAnalysis, options: TimelineOptions = {}): string {
  const { dossier } = analysis;
  const seenByShot = new Map((analysis.perception ?? []).map((p) => [p.n, p]));
  const lines = header(dossier, options.label ?? 'A');
  for (const shot of dossier.shots) {
    lines.push('', ...shotLines(shot, dossier, seenByShot.get(shot.n)));
  }
  return lines.join('\n');
}

/** The bounds every agent is told, and that validation enforces. */
export function videoBounds(dossier: CandidateDossier): { durationS: number; shotCount: number } {
  return { durationS: dossier.durationS, shotCount: dossier.shots.length };
}

/** The sentence that tells an agent the video's bounds. The fake backend reads it back. */
export function boundsLine(durationS: number, shotCount: number): string {
  return (
    `The video lasts ${Number(durationS.toFixed(1))} seconds and has ${shotCount} shots, ` +
    `numbered 1 to ${shotCount}.`
  );
}

export function parseBoundsLine(text: string): { durationS: number; shotCount: number } | null {
  const m = /The video lasts ([\d.]+) seconds and has (\d+) shots/.exec(text);
  return m ? { durationS: Number(m[1]), shotCount: Number(m[2]) } : null;
}
