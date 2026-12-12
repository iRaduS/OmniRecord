import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { CandidateDossierSchema, ShotPerceptionSchema } from '@omnirecord/contracts';
import { z } from 'zod';
import type { CandidateAnalysis } from '../../src/perception/timeline';

/** The hand-written analysis fixture: 6 shots, 15.4 s, one generated transition. */
export function loadAnalysisFixture(): CandidateAnalysis {
  const raw = JSON.parse(
    readFileSync(resolve(__dirname, 'candidate-analysis.json'), 'utf8'),
  ) as unknown;
  return z
    .object({ dossier: CandidateDossierSchema, perception: z.array(ShotPerceptionSchema) })
    .parse(raw);
}
