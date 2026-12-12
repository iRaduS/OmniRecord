/**
 * Encore geometry, ported from design/reference/encore_geometry.py.
 * Pure functions only: the mark, persona sigils, the radar and the retention curve.
 */

export const MARK = { alpha: 112, offset: 0.39, gapLogo: 0.1, gapSmall: 0.16 } as const;

/** Trim like Python's f"{v:.2f}".rstrip("0").rstrip(".") so paths match the reference byte for byte. */
export function fmt(v: number): string {
  const s = v.toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
  return s === '-0' ? '0' : s;
}

/**
 * The brand disc cut once by a straight gap: returns an SVG path with both pieces.
 * alpha: cut angle in degrees; d: the gap's centre line offset from centre in r; gap: width in r.
 */
export function discPieces(alpha = 112, d = 0.39, gap = 0.1, r = 50, cx = 50, cy = 50): string {
  const a = (alpha * Math.PI) / 180;
  const t: [number, number] = [Math.cos(a), Math.sin(a)];
  const n: [number, number] = [t[1], -t[0]];
  const c0 = d * r;
  const h = (gap * r) / 2;
  const chord = (c: number): [[number, number], [number, number]] => {
    const k = Math.sqrt(Math.max(r * r - c * c, 0));
    const p: [number, number] = [cx + c * n[0], cy + c * n[1]];
    return [
      [p[0] + k * t[0], p[1] + k * t[1]],
      [p[0] - k * t[0], p[1] - k * t[1]],
    ];
  };
  const [a1, a2] = chord(c0 - h);
  const [b1, b2] = chord(c0 + h);
  const la = c0 - h > 0 ? 1 : 0;
  const lb = c0 + h < 0 ? 1 : 0;
  const p1 = `M${fmt(a1[0])} ${fmt(a1[1])}L${fmt(a2[0])} ${fmt(a2[1])}A${fmt(r)} ${fmt(r)} 0 ${la} 0 ${fmt(a1[0])} ${fmt(a1[1])}Z`;
  const p2 = `M${fmt(b1[0])} ${fmt(b1[1])}L${fmt(b2[0])} ${fmt(b2[1])}A${fmt(r)} ${fmt(r)} 0 ${lb} 1 ${fmt(b1[0])} ${fmt(b1[1])}Z`;
  return p1 + p2;
}

export const MARK_PATH = discPieces(MARK.alpha, MARK.offset, MARK.gapLogo);
export const MARK_PATH_SMALL = discPieces(MARK.alpha, MARK.offset, MARK.gapSmall);

/** The sunset gradient stops, shared by the mark, the score disc and the hero. */
export const SUNSET_STOPS: ReadonlyArray<readonly [number, string]> = [
  [0, '#3C5FCB'],
  [0.4, '#943498'],
  [0.72, '#DA677A'],
  [1, '#FA9452'],
];

/** FNV-1a, 32 bit. Stable across platforms, so a persona key always gets the same sigil. */
export function hashKey(key: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/**
 * Sigil cuts drawn on the canvas for the demo personas. Every other key is hashed (DESIGN §7).
 * Keys are the ingestion persona keys used by the demo fixtures.
 */
const CANVAS_CUTS: Record<string, readonly [number, number]> = {
  'rave-kid': [60, 0.25],
  superfan: [0, 0.3],
  'casual-scroller': [90, 0.45],
  'audio-purist': [150, 0.1],
  'aesthetic-curator': [25, -0.35],
};

/** angle = hash mod 180, avoiding the logo's 112° ± 12°; offset in −0.45…0.45 from the same hash. */
export function sigilCut(key: string): { angle: number; offset: number } {
  const fixed = CANVAS_CUTS[key];
  if (fixed) return { angle: fixed[0], offset: fixed[1] };
  const h = hashKey(key);
  let angle = h % 180;
  if (Math.abs(angle - MARK.alpha) < 12) angle = (angle + 24) % 180;
  const offset = ((h >>> 8) % 901) / 1000 - 0.45;
  return { angle, offset: Math.round(offset * 100) / 100 };
}

export function sigilPath(key: string): string {
  const { angle, offset } = sigilCut(key);
  return discPieces(angle, offset, MARK.gapSmall);
}

/* ---------- Charts ---------- */

export const CRITERIA_ORDER = [
  'hook',
  'energy',
  'emotion',
  'artist',
  'crowd',
  'sound',
  'visual',
  'shareable',
] as const;
export type CriterionKey = (typeof CRITERIA_ORDER)[number];
export const CRITERIA_LABEL: Record<CriterionKey, string> = {
  hook: 'Hook',
  energy: 'Energy',
  emotion: 'Emotion',
  artist: 'Artist',
  crowd: 'Crowd',
  sound: 'Sound',
  visual: 'Visual',
  shareable: 'Shareable',
};

export interface RadarGeometry {
  rings: string[];
  spokes: { x1: number; y1: number; x2: number; y2: number }[];
  polygon: string;
  points: { key: CriterionKey; x: number; y: number; value: number }[];
  labels: { key: CriterionKey; x: number; y: number; anchor: 'start' | 'middle' | 'end' }[];
}

/** radar_svg: eight axes clockwise from the top, rings at 25/50/75/100. */
export function radarGeometry(
  values: Record<CriterionKey, number>,
  size: number,
  withLabels = true,
): RadarGeometry {
  const cx = size / 2;
  const cy = size / 2;
  const R = size / 2 - (withLabels ? 30 : 6);
  const n = CRITERIA_ORDER.length;
  const ang = (i: number) => -Math.PI / 2 + (i * 2 * Math.PI) / n;
  const pt = (i: number, f: number) =>
    [cx + R * f * Math.cos(ang(i)), cy + R * f * Math.sin(ang(i))] as const;
  const rings = [0.25, 0.5, 0.75, 1].map((f) =>
    CRITERIA_ORDER.map((_, i) => pt(i, f).map(fmt).join(',')).join(' '),
  );
  const spokes = CRITERIA_ORDER.map((_, i) => {
    const [x2, y2] = pt(i, 1);
    return { x1: cx, y1: cy, x2, y2 };
  });
  const points = CRITERIA_ORDER.map((key, i) => {
    const value = values[key];
    const [x, y] = pt(i, Math.max(0, Math.min(100, value)) / 100);
    return { key, x, y, value };
  });
  const polygon = points.map((p) => `${fmt(p.x)},${fmt(p.y)}`).join(' ');
  const labels = CRITERIA_ORDER.map((key, i) => {
    const c = Math.cos(ang(i));
    return {
      key,
      x: cx + (R + 15) * c,
      y: cy + (R + 15) * Math.sin(ang(i)) + 4,
      anchor: (Math.abs(c) < 0.3 ? 'middle' : c > 0 ? 'start' : 'end') as
        'start' | 'middle' | 'end',
    };
  });
  return { rings, spokes, polygon, points, labels };
}

/** One persona's viewing: its audience weight and the second it stopped (per repeat). */
export interface PersonaWatch {
  key: string;
  weight: number;
  watchedUntilS: number[];
}

/**
 * retention[t] = Σ_p w_p · share of p's repeats still watching at t, for t = 0…D (docs/SWARM.md §6).
 * A repeat that watched to the end counts as watching at t = D.
 */
export function retentionFromWatches(watches: PersonaWatch[], durationS: number): number[] {
  const D = Math.round(durationS);
  const total = watches.reduce((s, p) => s + p.weight, 0) || 1;
  const out: number[] = [];
  for (let t = 0; t <= D; t++) {
    let r = 0;
    for (const p of watches) {
      if (p.watchedUntilS.length === 0) continue;
      const still = p.watchedUntilS.filter((w) => w >= t).length / p.watchedUntilS.length;
      r += (p.weight / total) * still;
    }
    out.push(Math.round(r * 10000) / 10000);
  }
  return out;
}

/** Where each persona first scrolls away (earliest repeat that stopped before the end). */
export function dropEvents(
  watches: PersonaWatch[],
  durationS: number,
): { key: string; t: number }[] {
  const out: { key: string; t: number }[] = [];
  for (const p of watches) {
    const early = p.watchedUntilS.filter((w) => w < durationS);
    if (early.length) out.push({ key: p.key, t: Math.min(...early) });
  }
  return out.sort((a, b) => a.t - b.t);
}

/** Collapse a per-second series to the step changes the line draws. */
export function retentionSteps(retention: number[]): { t: number; r: number }[] {
  const steps: { t: number; r: number }[] = [];
  retention.forEach((r, t) => {
    const prev = steps[steps.length - 1];
    if (!prev || prev.r !== r) steps.push({ t, r });
  });
  return steps;
}

/** retention_svg: the step path and its area for a W × H box (18 px reserved for x labels). */
export function retentionPath(retention: number[], W: number, H: number) {
  const D = Math.max(1, retention.length - 1);
  const X = (t: number) => (t / D) * W;
  const Y = (r: number) => (1 - r) * (H - 18) + 2;
  const steps = retentionSteps(retention);
  let d = `M0 ${fmt(Y(steps[0]?.r ?? 1))}`;
  steps.slice(1).forEach(({ t, r }) => {
    d += `H${fmt(X(t))}V${fmt(Y(r))}`;
  });
  d += `H${fmt(W)}`;
  const area = `${d}V${fmt(H - 16)}H0Z`;
  return { d, area, X, Y, D };
}

/** First second where retention drops below 0.5, or null. */
export function halfLife(retention: number[]): number | null {
  const i = retention.findIndex((r) => r < 0.5);
  return i === -1 ? null : i;
}
