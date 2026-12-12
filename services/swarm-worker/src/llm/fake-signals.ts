/**
 * Reads the timeline text back into numbers, for the fake backend only. It relies on the
 * exact format of perception/timeline.ts, which the timeline tests pin down.
 */
import { parseBoundsLine } from '../perception/timeline';

export interface TimelineShot {
  n: number;
  start: number;
  end: number;
  labels: string[];
  generated: boolean;
  onBeat: boolean;
  /** 0–1, from the music block. */
  music: number;
  /** 0–1, from the caption; null without perception. */
  visualEnergy: number | null;
  performer: boolean | null;
  crowd: boolean | null;
}

export interface TimelineSignals {
  durationS: number;
  shotCount: number;
  distinctClips: number | null;
  cutsOnBeat: number;
  clippingRatio: number;
  rises: number[];
  shots: TimelineShot[];
}

const BLOCKS = '▁▂▃▄▅▆▇█';
const SHOT = /^\[\d+:\d{2}-\d+:\d{2}\] SHOT (\d+) \((.*)\)$/;

const seconds = (clock: string) => {
  const [m, s] = clock.trim().split(':').map(Number);
  return (m ?? 0) * 60 + (s ?? 0);
};

export function readTimeline(text: string): TimelineSignals | null {
  const bounds = parseBoundsLine(text);
  if (!bounds) return null;
  const clips = /\d+ shots? from (\d+) fan clips?/.exec(text);
  const beat = /Cuts on the beat: (\d+)%/.exec(text);
  const clipping = /clipping on ([\d.]+)% of samples/.exec(text);
  const rises = /Big energy rises at: (.*?) {3}Cuts/.exec(text)?.[1] ?? 'none';

  const shots: TimelineShot[] = [];
  let cursor = 0;
  const lines = text.split('\n');
  lines.forEach((line, i) => {
    const m = SHOT.exec(line);
    if (!m) return;
    const parts = m[2]!.split('; ');
    const length = Number.parseFloat(parts[0] ?? '0');
    const music = parts.find((p) => p.startsWith('music '))?.slice(6) ?? '▄';
    const labels = parts
      .slice(1)
      .filter(
        (p) => !p.startsWith('music ') && p !== 'generated transition' && p !== 'cut on the beat',
      )
      .flatMap((p) => p.split(', '));
    const details = lines[i + 2]?.startsWith('   ') ? lines[i + 2]! : '';
    const energy = /visual energy (\d+)\/10/.exec(details);
    const shows = /shows: ([^;]+)/.exec(details)?.[1];
    shots.push({
      n: Number(m[1]),
      start: cursor,
      end: cursor + length,
      labels,
      generated: parts.includes('generated transition'),
      onBeat: parts.includes('cut on the beat'),
      music: (BLOCKS.indexOf(music) + 0.5) / BLOCKS.length,
      visualEnergy: energy ? Number(energy[1]) / 10 : null,
      performer: shows ? shows.includes('performer') && !shows.startsWith('no ') : null,
      crowd: shows ? /\bcrowd\b/.test(shows) && !shows.startsWith('no ') : null,
    });
    cursor += length;
  });

  return {
    ...bounds,
    distinctClips: clips ? Number(clips[1]) : null,
    cutsOnBeat: beat ? Number(beat[1]) / 100 : 0.5,
    clippingRatio: clipping ? Number(clipping[1]) / 100 : 0,
    rises: rises === 'none' ? [] : rises.split(', ').map(seconds),
    shots,
  };
}
