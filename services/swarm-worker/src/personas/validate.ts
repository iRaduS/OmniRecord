/**
 * Checks on a parsed verdict beyond its schema (docs/SWARM.md §5, validation 2 and 3).
 * Out-of-range values are clamped, not rejected: the rest of the verdict is still usable,
 * and every clamp is reported. Anomalies are kept and flagged, never dropped.
 */
import type { Verdict } from '@omnirecord/contracts';
import { taste, type CriteriaWeights } from '../aggregate/scoring';

/** `overall` further than this from the weighted criteria mean marks an anomaly. */
export const ANOMALY_POINTS = 25;

export interface CheckedVerdict {
  verdict: Verdict;
  anomaly: boolean;
  /** Human-readable notes about every clamp, for the evaluation's log line. */
  adjustments: string[];
}

export function checkVerdict(
  verdict: Verdict,
  bounds: { durationS: number; shotCount: number },
  criteriaWeights: CriteriaWeights,
): CheckedVerdict {
  const adjustments: string[] = [];
  const D = bounds.durationS;
  const S = bounds.shotCount;
  const shot = (field: 'favoriteShot' | 'leastFavoriteShot') => {
    if (verdict[field] <= S) return verdict[field];
    adjustments.push(`${field} ${verdict[field]} > ${S} shots, clamped`);
    return S;
  };
  let watchedUntilS = verdict.watchedUntilS;
  if (watchedUntilS > D) {
    adjustments.push(`watchedUntilS ${watchedUntilS} > ${D} s, clamped`);
    watchedUntilS = D;
  }
  const moments = verdict.moments.map((m) => {
    if (m.t <= D) return m;
    adjustments.push(`moment at ${m.t} s > ${D} s, clamped`);
    return { ...m, t: D };
  });
  const checked: Verdict = {
    ...verdict,
    moments,
    watchedUntilS,
    favoriteShot: shot('favoriteShot'),
    leastFavoriteShot: shot('leastFavoriteShot'),
  };
  const mean = taste(checked.criteria, criteriaWeights);
  return {
    verdict: checked,
    anomaly: Math.abs(checked.overall - mean) > ANOMALY_POINTS,
    adjustments,
  };
}
