/**
 * swarm.aggregate as one pure function: verdicts in, candidate_scores out (docs/SWARM.md §6).
 */
import {
  CRITERIA,
  normalizeWeights,
  type CandidateScore,
  type EvaluationStatus,
  type PersonaScore,
  type SwarmConfig,
  type Verdict,
} from '@omnirecord/contracts';
import {
  absoluteAppeal,
  disagreement,
  feoScore,
  halfLife,
  hookRetention,
  isPolarizing,
  rankCandidates,
  readPersona,
  relativeIndex,
  retentionCurve,
  roundTo,
  weightedMean,
  type CriteriaScores,
  type PersonaReading,
  type PsCell,
} from './scoring';

export interface AggregateCandidate {
  id: string;
  /** OmniMix's index within the render: the last tie-break. */
  index: number;
  durationS: number;
  /** craftScore from the editor pass, or null if it failed. */
  craft: number | null;
}

export interface AggregatePersona {
  key: string;
  /** Audience weight from ingestion; renormalized here over the enabled personas. */
  weight: number;
}

export interface AggregateEvaluation {
  candidateId: string;
  personaKey: string;
  repeat: number;
  status: EvaluationStatus;
  /** Validated (and clamped) verdict when status is done. */
  verdict: Verdict | null;
  anomaly: boolean;
  error: string | null;
}

export interface AggregateInput {
  candidates: readonly AggregateCandidate[];
  personas: readonly AggregatePersona[];
  evaluations: readonly AggregateEvaluation[];
  config: Pick<SwarmConfig, 'criteriaWeights' | 'feoWeights' | 'topK'>;
}

export interface AggregateResult {
  /** Ordered by rank. */
  scores: CandidateScore[];
  /** Candidate ids with rank ≤ topK (scored candidates only). */
  topK: string[];
  verdicts: { total: number; done: number; failed: number };
}

const r1 = (value: number) => roundTo(value, 1);

function roundCriteria(criteria: CriteriaScores): CriteriaScores {
  return Object.fromEntries(CRITERIA.map((k) => [k, r1(criteria[k])])) as CriteriaScores;
}

function personaStatus(rows: readonly AggregateEvaluation[]): EvaluationStatus {
  if (rows.some((r) => r.status === 'done' && r.verdict)) return 'done';
  if (rows.some((r) => r.status === 'running')) return 'running';
  if (rows.length === 0 || rows.some((r) => r.status === 'queued')) return 'queued';
  return 'failed';
}

function personaScoreRow(
  key: string,
  rows: readonly AggregateEvaluation[],
  reading: PersonaReading | null,
): PersonaScore {
  const status = personaStatus(rows);
  const valid = rows
    .filter((r) => r.status === 'done' && r.verdict)
    .sort((a, b) => a.repeat - b.repeat);
  const first = valid[0]?.verdict ?? null;
  const lastError =
    status === 'failed'
      ? ([...rows].sort((a, b) => b.repeat - a.repeat).find((r) => r.error)?.error ?? 'failed')
      : null;
  return {
    personaKey: key,
    status,
    anomaly: valid.some((r) => r.anomaly),
    error: lastError,
    personaScore: reading ? r1(reading.ps) : null,
    taste: reading ? r1(reading.taste) : null,
    watch: reading ? r1(reading.watch) : null,
    share: reading ? r1(reading.share) : null,
    watchedUntilS: reading ? reading.watchedUntilS.map(r1) : [],
    comment: first?.comment ?? null,
    why: first?.why ?? null,
    criteria: reading ? roundCriteria(reading.criteria) : null,
  };
}

export function aggregateRender(input: AggregateInput): AggregateResult {
  const { criteriaWeights, feoWeights, topK } = input.config;
  const personas = normalizeWeights([...input.personas]);
  const weightOf = Object.fromEntries(personas.map((p) => [p.key, p.weight]));
  const cells: PsCell[] = [];

  const partial = input.candidates.map((candidate) => {
    const readings = personas.map((p) => {
      const rows = input.evaluations.filter(
        (e) => e.candidateId === candidate.id && e.personaKey === p.key,
      );
      const repeats = rows.filter((r) => r.status === 'done' && r.verdict).map((r) => r.verdict!);
      const reading = readPersona(repeats, candidate.durationS, criteriaWeights);
      if (reading) cells.push({ candidateId: candidate.id, personaKey: p.key, ps: reading.ps });
      return { persona: p, rows, reading };
    });
    const scored = readings.filter((r) => r.reading != null) as {
      persona: AggregatePersona;
      reading: PersonaReading;
    }[];
    const entries = scored.map((s) => ({ weight: s.persona.weight, ps: s.reading.ps }));
    const absolute = scored.length ? absoluteAppeal(entries) : null;
    return { candidate, readings, scored, entries, absolute };
  });

  const relative = relativeIndex(
    cells,
    weightOf,
    Object.fromEntries(partial.map((p) => [p.candidate.id, p.absolute])),
  );

  const unranked = partial.map(({ candidate, readings, scored, entries, absolute }) => {
    const rel = relative[candidate.id] ?? null;
    const retention = retentionCurve(
      scored.map((s) => ({ weight: s.persona.weight, watchedUntilS: s.reading.watchedUntilS })),
      candidate.durationS,
    );
    const spread = scored.length ? disagreement(entries) : null;
    const weightedCriteria = scored.length
      ? (Object.fromEntries(
          CRITERIA.map((k) => [
            k,
            weightedMean(
              scored.map((s) => ({ weight: s.persona.weight, value: s.reading.criteria[k] })),
            ),
          ]),
        ) as CriteriaScores)
      : null;
    const shareIntent = scored.length
      ? weightedMean(scored.map((s) => ({ weight: s.persona.weight, value: s.reading.share })))
      : null;
    const feo =
      absolute != null && rel != null
        ? feoScore({ absolute, relative: rel, craft: candidate.craft }, feoWeights)
        : null;
    const byPersona = readings.map((r) => personaScoreRow(r.persona.key, r.rows, r.reading));
    const topComments = [...readings]
      .sort(
        (a, b) => b.persona.weight - a.persona.weight || (a.persona.key < b.persona.key ? -1 : 1),
      )
      .map((r) => byPersona.find((b) => b.personaKey === r.persona.key)!)
      .filter((b) => b.comment)
      .map((b) => ({ personaKey: b.personaKey, comment: b.comment! }));
    const hook = hookRetention(retention);
    return {
      id: candidate.id,
      index: candidate.index,
      feo,
      hookRetention: hook,
      disagreement: spread,
      score: {
        candidateId: candidate.id,
        rank: 0,
        feo,
        absolute: absolute != null ? r1(absolute) : null,
        relative: rel != null ? r1(rel) : null,
        craft: candidate.craft != null ? r1(candidate.craft) : null,
        shareIntent: shareIntent != null ? r1(shareIntent) : null,
        criteria: weightedCriteria ? roundCriteria(weightedCriteria) : null,
        retention,
        hookRetention: hook,
        halfLifeS: halfLife(retention),
        disagreement: spread != null ? r1(spread) : null,
        polarizing: isPolarizing(spread),
        topComments,
        byPersona,
      } satisfies CandidateScore,
    };
  });

  const ranked = rankCandidates(unranked);
  const scores = ranked.map((item, i) => ({ ...item.score, rank: i + 1 }));
  const total = input.evaluations.length;
  return {
    scores,
    topK: scores.filter((s) => s.feo != null && s.rank <= topK).map((s) => s.candidateId),
    verdicts: {
      total,
      done: input.evaluations.filter((e) => e.status === 'done' && e.verdict).length,
      failed: input.evaluations.filter((e) => e.status === 'failed').length,
    },
  };
}
