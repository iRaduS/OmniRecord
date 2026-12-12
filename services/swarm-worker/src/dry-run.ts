/**
 * Scores 3 fixture candidates with 5 fixture personas, with no database, queue or OmniMix,
 * and prints candidate_scores and the top 3.
 *
 *   yarn workspace @omnirecord/swarm-worker swarm:dry-run              fake backend
 *   yarn workspace @omnirecord/swarm-worker swarm:dry-run --use-env    LLM_* from .env (sanity set)
 *   options: --json (candidate_scores only), --repeats <1-3>
 */
import { SwarmConfigSchema, type CandidateScore } from '@omnirecord/contracts';
import { loadDotenv, parseLlmEnv } from './config/env';
import { fixtureCandidates } from './fixtures/candidates';
import { FIXTURE_FACTS, FIXTURE_PERSONAS } from './fixtures/personas';
import { LlmBackendSchema } from './llm/backends';
import { LlmRegistry } from './llm/registry';
import { fanbaseContext } from './personas/prompt';
import { scoreRender } from './swarm/pipeline';

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name);
  return i === -1 ? undefined : process.argv[i + 1];
}

/** Pretty JSON with number arrays (retention, watchedUntilS) kept on one line. */
export function formatScores(scores: CandidateScore[]): string {
  return JSON.stringify(scores, null, 2).replace(
    /\[\n\s+(-?[\d.e+-]+(?:,\n\s+-?[\d.e+-]+)*)\n\s+\]/g,
    (_, inner: string) => `[${inner.split(/,\s+/).join(', ')}]`,
  );
}

const pad = (value: unknown, width: number) => String(value ?? '—').padEnd(width);

async function main(): Promise<void> {
  const useEnv = process.argv.includes('--use-env');
  const jsonOnly = process.argv.includes('--json');
  const config = SwarmConfigSchema.parse({ repeats: Number(arg('--repeats') ?? 1) });

  let registry: LlmRegistry;
  if (useEnv) {
    loadDotenv();
    registry = LlmRegistry.fromEnv(parseLlmEnv(process.env));
  } else {
    const fake = LlmBackendSchema.parse({ id: 'fake', kind: 'fake' });
    registry = new LlmRegistry([fake], { vision: 'fake', editor: 'fake', persona: 'fake' });
  }

  const candidates = fixtureCandidates();
  const out = await scoreRender(
    {
      candidates,
      personas: FIXTURE_PERSONAS,
      config,
      fanbase: fanbaseContext(FIXTURE_FACTS),
    },
    registry,
  );
  const { scores, topK, verdicts } = out.result;
  if (jsonOnly) {
    process.stdout.write(`${formatScores(scores)}\n`);
    return;
  }

  const byId = new Map(candidates.map((c) => [c.id, c]));
  const name = new Map(FIXTURE_PERSONAS.map((p) => [p.key, p.name]));
  const persona = registry.role('persona').target;
  const editor = registry.role('editor').target;
  const show = (t: { backendId: string; model?: string }) =>
    t.model ? `${t.backendId}:${t.model}` : t.backendId;
  const lines = [
    `Swarm dry run: ${FIXTURE_PERSONAS.length} personas × ${candidates.length} candidates × ` +
      `${config.repeats} repeat(s); persona=${show(persona)}, editor=${show(editor)}`,
    `${verdicts.done}/${verdicts.total} verdicts, ${verdicts.failed} failed, ${out.llmCalls} LLM calls, ` +
      `quorum ${out.quorumMet ? 'met' : 'NOT met'}`,
    '',
    `${pad('rank', 6)}${pad('video', 7)}${pad('edit', 8)}${pad('FEO', 6)}${pad('A', 7)}${pad('R', 7)}` +
      `${pad('C', 7)}${pad('hook', 7)}${pad('half', 6)}${pad('disagree', 10)}share`,
    ...scores.map((s) => {
      const c = byId.get(s.candidateId)!;
      return (
        `${pad(s.rank, 6)}${pad(c.letter, 7)}${pad(c.edit, 8)}${pad(s.feo, 6)}${pad(s.absolute, 7)}` +
        `${pad(s.relative, 7)}${pad(s.craft, 7)}${pad(s.hookRetention, 7)}${pad(s.halfLifeS, 6)}` +
        `${pad(s.disagreement, 4)}${pad(s.polarizing ? '(pol.)' : '', 6)}${s.shareIntent ?? '—'}`
      );
    }),
    '',
    `Top ${topK.length}:`,
    ...topK.map((id, i) => {
      const s = scores.find((x) => x.candidateId === id)!;
      const c = byId.get(id)!;
      const top = s.topComments[0];
      const editorNote = out.editor[id];
      return [
        `  ${i + 1}. Video ${c.letter} (${c.edit} edit): FEO ${s.feo}`,
        top ? `     "${top.comment}" (${name.get(top.personaKey)})` : '',
        editorNote && 'review' in editorNote ? `     editor: ${editorNote.review.notes}` : '',
      ]
        .filter(Boolean)
        .join('\n');
    }),
  ];
  const order = scores.map((s) => byId.get(s.candidateId)!.edit).join(' > ');
  lines.push(
    '',
    `Sanity set: ${order} (${order === 'strong > naive > bad' ? 'as expected' : 'UNEXPECTED'})`,
  );
  lines.push('', 'candidate_scores:', formatScores(scores));
  process.stdout.write(`${lines.join('\n')}\n`);
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
