/**
 * The FEO formulas of docs/SWARM.md §6 as pure functions. No I/O, no rounding until the
 * caller formats its output, except where SWARM.md says so (the FEO itself is an integer).
 */
import { CRITERIA, type Criterion } from '@omnirecord/contracts';

export const PERSONA_SCORE_WEIGHTS = { taste: 0.5, watch: 0.3, share: 0.2 } as const;
/** Spread of the relative index: one weighted standard deviation is worth 20 points. */
export const RELATIVE_SPREAD = 20;
/** Standard deviations below one point are treated as one point (SWARM.md §6, decisions). */
export const MIN_STD = 1;
export const HOOK_SECONDS = 3;
export const POLARIZING_THRESHOLD = 20;

export type CriteriaScores = Record<Criterion, number>;
export type CriteriaWeights = Record<Criterion, number>;
export interface FeoWeights {
  absolute: number;
  relative: number;
  craft: number;
}

export function clamp(value: number, min = 0, max = 100): number {
  return Math.min(max, Math.max(min, value));
}

export function roundTo(value: number, decimals: number): number {
  const f = 10 ** decimals;
  return Math.round(value * f) / f;
}

/** Weighted mean that renormalizes the weights it is given. Empty or all-zero weights: NaN. */
export function weightedMean(items: readonly { weight: number; value: number }[]): number {
  const total = items.reduce((s, i) => s + i.weight, 0);
  if (items.length === 0 || total <= 0) return Number.NaN;
  return items.reduce((s, i) => s + i.weight * i.value, 0) / total;
}

/** Weighted population standard deviation, with the weights renormalized. */
export function weightedStd(items: readonly { weight: number; value: number }[]): number {
  const mean = weightedMean(items);
  if (Number.isNaN(mean)) return Number.NaN;
  const variance = weightedMean(
    items.map((i) => ({ weight: i.weight, value: (i.value - mean) ** 2 })),
  );
  return Math.sqrt(variance);
}

/** taste(c,p) = Σ_k criteriaWeights[k] · criteria_k(c,p). Weights are validated to sum to 1. */
export function taste(criteria: CriteriaScores, weights: CriteriaWeights): number {
  return CRITERIA.reduce((s, k) => s + weights[k] * criteria[k], 0);
}

/** watch(c,p) = 100 · watchedUntilS / D, clamped to 0–100. */
export function watchPercent(watchedUntilS: number, durationS: number): number {
  if (durationS <= 0) return 0;
  return clamp((100 * watchedUntilS) / durationS);
}

/** ps(c,p) = 0.5 · taste + 0.3 · watch + 0.2 · wouldShare. */
export function personaScore(parts: { taste: number; watch: number; share: number }): number {
  const w = PERSONA_SCORE_WEIGHTS;
  return w.taste * parts.taste + w.watch * parts.watch + w.share * parts.share;
}

/** The parts of a verdict that aggregation reads. */
export interface VerdictReading {
  criteria: CriteriaScores;
  watchedUntilS: number;
  wouldShare: number;
}

/** One persona on one candidate, averaged over its valid repeats. */
export interface PersonaReading {
  taste: number;
  watch: number;
  share: number;
  ps: number;
  criteria: CriteriaScores;
  watchedUntilS: number[];
}

/**
 * Average a persona's repeats. ps is linear in its parts, so the mean of per-repeat scores
 * equals the score of the averaged parts. Returns null when there is no valid repeat.
 */
export function readPersona(
  repeats: readonly VerdictReading[],
  durationS: number,
  criteriaWeights: CriteriaWeights,
): PersonaReading | null {
  if (repeats.length === 0) return null;
  const mean = (f: (r: VerdictReading) => number) =>
    repeats.reduce((s, r) => s + f(r), 0) / repeats.length;
  const criteria = Object.fromEntries(
    CRITERIA.map((k) => [k, mean((r) => r.criteria[k])]),
  ) as CriteriaScores;
  const t = mean((r) => taste(r.criteria, criteriaWeights));
  const watch = mean((r) => watchPercent(r.watchedUntilS, durationS));
  const share = mean((r) => r.wouldShare);
  return {
    taste: t,
    watch,
    share,
    ps: personaScore({ taste: t, watch, share }),
    criteria,
    watchedUntilS: repeats.map((r) => r.watchedUntilS),
  };
}

/** A(c) = Σ_p w_p · ps(c,p), weights renormalized over the personas that have a score. */
export function absoluteAppeal(entries: readonly { weight: number; ps: number }[]): number {
  return weightedMean(entries.map((e) => ({ weight: e.weight, value: e.ps })));
}

/** disagreement(c) = weighted standard deviation of ps(c,·). */
export function disagreement(entries: readonly { weight: number; ps: number }[]): number {
  return weightedStd(entries.map((e) => ({ weight: e.weight, value: e.ps })));
}

export function isPolarizing(value: number | null): boolean {
  return value != null && value > POLARIZING_THRESHOLD;
}

export interface PsCell {
  candidateId: string;
  personaKey: string;
  ps: number;
}

/**
 * Relative index per candidate:
 *   z(c,p) = (ps(c,p) − mean_c ps(·,p)) / max(std_c ps(·,p), MIN_STD)   (population std)
 *   R(c)   = clamp(50 + 20 · Σ_p w'_p · z(c,p), 0, 100)
 * where w' renormalizes the persona weights over the personas that scored c, and each persona
 * is standardized over the candidates it scored. With fewer than two scored candidates,
 * R(c) = A(c). Candidates with no score get null.
 */
export function relativeIndex(
  cells: readonly PsCell[],
  personaWeights: Readonly<Record<string, number>>,
  absolute: Readonly<Record<string, number | null>>,
): Record<string, number | null> {
  const candidateIds = Object.keys(absolute);
  const scored = candidateIds.filter((id) => cells.some((c) => c.candidateId === id));
  const out: Record<string, number | null> = {};
  if (scored.length < 2) {
    for (const id of candidateIds) out[id] = absolute[id] ?? null;
    return out;
  }
  const byPersona = new Map<string, PsCell[]>();
  for (const cell of cells) {
    const list = byPersona.get(cell.personaKey) ?? [];
    list.push(cell);
    byPersona.set(cell.personaKey, list);
  }
  const z = new Map<string, number>(); // `${candidateId}\u0000${personaKey}`
  for (const [personaKey, list] of byPersona) {
    const values = list.map((c) => c.ps);
    const mean = values.reduce((s, v) => s + v, 0) / values.length;
    const std = Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length);
    const scale = Math.max(std, MIN_STD);
    for (const cell of list)
      z.set(`${cell.candidateId}\u0000${personaKey}`, (cell.ps - mean) / scale);
  }
  for (const id of candidateIds) {
    const mine = cells.filter((c) => c.candidateId === id);
    if (mine.length === 0) {
      out[id] = null;
      continue;
    }
    const sum = weightedMean(
      mine.map((c) => ({
        weight: personaWeights[c.personaKey] ?? 0,
        value: z.get(`${id}\u0000${c.personaKey}`) ?? 0,
      })),
    );
    out[id] = clamp(50 + RELATIVE_SPREAD * (Number.isNaN(sum) ? 0 : sum));
  }
  return out;
}

/**
 * FEO(c) = round(wa · A + wr · R + wc · C). Without a craft score (editor pass failed) the
 * remaining weights are renormalized: round((wa · A + wr · R) / (wa + wr)).
 */
export function feoScore(
  parts: { absolute: number; relative: number; craft: number | null },
  weights: FeoWeights,
): number {
  if (parts.craft == null) {
    const total = weights.absolute + weights.relative;
    const value =
      total > 0
        ? (weights.absolute * parts.absolute + weights.relative * parts.relative) / total
        : 0;
    return Math.round(clamp(value));
  }
  return Math.round(
    clamp(
      weights.absolute * parts.absolute +
        weights.relative * parts.relative +
        weights.craft * parts.craft,
    ),
  );
}

export interface PersonaWatches {
  weight: number;
  /** One value per valid repeat. */
  watchedUntilS: readonly number[];
}

/**
 * retention[t] = Σ_p w'_p · (share of p's repeats with watchedUntilS ≥ t), t = 0 … floor(D).
 * w' renormalizes over personas with at least one repeat. floor(D) keeps a full watch at 1
 * on the last sample. Values are rounded to 4 decimals.
 */
export function retentionCurve(watches: readonly PersonaWatches[], durationS: number): number[] {
  const valid = watches.filter((w) => w.watchedUntilS.length > 0);
  const total = valid.reduce((s, w) => s + w.weight, 0);
  const last = Math.max(0, Math.floor(durationS));
  const out: number[] = [];
  if (valid.length === 0 || total <= 0) return out;
  for (let t = 0; t <= last; t++) {
    let r = 0;
    for (const w of valid) {
      const still = w.watchedUntilS.filter((s) => s >= t).length / w.watchedUntilS.length;
      r += (w.weight / total) * still;
    }
    out.push(roundTo(r, 4));
  }
  return out;
}

/** Retention at t = 3 s (the last sample for videos shorter than that). */
export function hookRetention(retention: readonly number[]): number | null {
  if (retention.length === 0) return null;
  return retention[Math.min(HOOK_SECONDS, retention.length - 1)] ?? null;
}

/** First second where retention drops below 0.5; null if it never does. */
export function halfLife(retention: readonly number[]): number | null {
  const t = retention.findIndex((r) => r < 0.5);
  return t === -1 ? null : t;
}

export interface RankItem {
  id: string;
  /** OmniMix's candidate index: the last, deterministic tie-break. */
  index: number;
  feo: number | null;
  hookRetention: number | null;
  disagreement: number | null;
}

/**
 * Order for ranking: FEO (the displayed integer) descending, then hook retention descending,
 * then disagreement ascending, then candidate index, then id. Unscored candidates go last.
 * Hook retention and disagreement compare at their displayed precision (4 and 1 decimals),
 * so float noise can't decide a tie.
 */
export function compareForRank(a: RankItem, b: RankItem): number {
  if ((a.feo == null) !== (b.feo == null)) return a.feo == null ? 1 : -1;
  if (a.feo != null && b.feo != null && a.feo !== b.feo) return b.feo - a.feo;
  const hookA = roundTo(a.hookRetention ?? 0, 4);
  const hookB = roundTo(b.hookRetention ?? 0, 4);
  if (hookA !== hookB) return hookB - hookA;
  const disA = roundTo(a.disagreement ?? Number.POSITIVE_INFINITY, 1);
  const disB = roundTo(b.disagreement ?? Number.POSITIVE_INFINITY, 1);
  if (disA !== disB) return disA - disB;
  if (a.index !== b.index) return a.index - b.index;
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}

export function rankCandidates<T extends RankItem>(items: readonly T[]): T[] {
  return [...items].sort(compareForRank);
}
