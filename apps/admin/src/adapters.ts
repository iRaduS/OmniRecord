import {
  dropEvents,
  fmtTime,
  type CandidateData,
  type PersonaInfo,
  type PersonaSlot,
  type SwarmCell,
  type VerdictCardData,
} from '@omnirecord/ui';
import type {
  CandidateResult,
  CandidatesResponse,
  PersonaVerdict,
  RenderProgress,
} from '@omnirecord/contracts';

/** Colour slots follow persona order as delivered (heaviest first), never the current filter or rank. */
export function toPersonaInfo(
  list: { key: string; name: string; weight: number }[],
): PersonaInfo[] {
  return list.map((p, i) => ({
    key: p.key,
    name: p.name,
    weight: p.weight,
    slot: (i < 6 ? i + 1 : null) as PersonaSlot,
  }));
}

export function watchLine(watched: number[], durationS: number): string | undefined {
  if (!watched.length) return undefined;
  const D = Math.round(durationS);
  if (watched.every((w) => w >= D)) return `watched all ${fmtTime(D)}`;
  if (watched.every((w) => w < D)) return `scrolled away at ${fmtTime(Math.min(...watched))}`;
  return `watched ${fmtTime(watched.reduce((a, b) => a + b, 0) / watched.length)} on average`;
}

export function toVerdictCard(
  v: PersonaVerdict,
  persona: PersonaInfo,
  durationS: number,
): VerdictCardData {
  const state =
    v.status === 'failed'
      ? 'failed'
      : v.status === 'done'
        ? v.anomaly
          ? 'anomaly'
          : 'done'
        : 'pending';
  return {
    persona,
    state,
    watchLine: watchLine(v.watchedUntilS, durationS),
    comment: v.comment ?? undefined,
    why: v.why ?? undefined,
    error: v.error ?? undefined,
    score:
      v.personaScore != null && v.taste != null && v.watch != null && v.share != null
        ? {
            score: Math.round(v.personaScore),
            taste: v.taste,
            watch: v.watch,
            share: v.share,
            criteria: v.criteria ?? undefined,
          }
        : undefined,
  };
}

export function toCandidate(c: CandidateResult, personas: PersonaInfo[]): CandidateData {
  const done = c.byPersona.filter((v) => v.status === 'done' && v.personaScore != null);
  const sorted = [...done].sort((a, b) => (b.personaScore ?? 0) - (a.personaScore ?? 0));
  const name = (k: string) => personas.find((p) => p.key === k)?.name ?? k;
  const polarizing =
    c.disagreement != null && c.disagreement > 20 && sorted.length >= 2
      ? {
          spread: Math.round(c.disagreement),
          high: { name: name(sorted[0]!.personaKey), score: Math.round(sorted[0]!.personaScore!) },
          low: {
            name: name(sorted[sorted.length - 1]!.personaKey),
            score: Math.round(sorted[sorted.length - 1]!.personaScore!),
          },
        }
      : undefined;
  return {
    id: c.id,
    letter: c.letter,
    rank: c.rank,
    durationS: c.durationS,
    feo: c.feo,
    parts:
      c.absolute != null && c.relative != null && c.craft != null
        ? {
            absolute: Math.round(c.absolute),
            relative: Math.round(c.relative),
            craft: Math.round(c.craft),
          }
        : undefined,
    shareIntent: c.shareIntent ?? undefined,
    watchThrough: c.retention.length
      ? Math.round((c.retention[c.retention.length - 1] ?? 0) * 100)
      : undefined,
    criteria: c.criteria ?? undefined,
    retention: c.retention.length ? c.retention : undefined,
    drops: dropEvents(
      c.byPersona.map((v) => ({ key: v.personaKey, weight: 0, watchedUntilS: v.watchedUntilS })),
      c.durationS,
    ),
    editorNote: c.editorNote ?? undefined,
    polarizing,
    posterUrl: c.posterUrl,
    seed: c.letter.charCodeAt(0) * 3,
  };
}

/** Every candidate is scored. OmniMix finishing (`status: completed`) comes earlier, before the Swarm. */
export const isScored = (p: RenderProgress) =>
  p.steps.find((s) => s.key === 'score')?.status === 'done';

export function swarmCells(p: RenderProgress): SwarmCell[] {
  return p.swarm.cells.map((c) => ({
    personaKey: c.personaKey,
    candidateId: c.candidateId,
    repeats: c.repeats.map((r) => ({
      state: r.status === 'done' ? (r.anomaly ? 'anomaly' : 'done') : r.status,
      score: r.personaScore,
      error: r.error,
    })),
  }));
}

export function quorumText(v: CandidatesResponse['verdicts'], quorum: number) {
  return `${v.done} of ${v.total} verdicts. Scored at quorum (${Math.round(quorum * 100)}%).`;
}
