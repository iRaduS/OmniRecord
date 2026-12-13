/**
 * The swarm's job handlers on the database (docs/SWARM.md §1): each loads its rows, runs the
 * same functions as the in-memory pipeline, and writes its result. Idempotent: a job whose row
 * already moved on returns at once. The API's orchestrator decides what runs next.
 */
import { Injectable } from '@nestjs/common';
import {
  CandidateDossierSchema,
  FanbaseFactsSchema,
  PersonaCardSchema,
  ShotPerceptionSchema,
  SwarmConfigSchema,
  DEFAULT_SWARM_CONFIG,
  VerdictSchema,
  type CandidateDossier,
  type ShotPerception,
  type SwarmConfig,
} from '@omnirecord/contracts';
import { Prisma } from '@omnirecord/db';
import { NonRetryableJobError } from '@omnirecord/queue';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { z } from 'zod';
import { AgentFailedError } from '../agents/errors';
import { aggregateRender } from '../aggregate/aggregate';
import { personaScore, taste, watchPercent } from '../aggregate/scoring';
import { runEditorPass } from '../editor/editor';
import { LlmRegistry } from '../llm/registry';
import { summarizeCalls } from '../llm/structured';
import { LlmError, type LlmResult } from '../llm/types';
import { perceiveBatch, perceptionBatches, type Image } from '../perception/perceive';
import { renderTimeline, type CandidateAnalysis } from '../perception/timeline';
import { evaluatePersona } from '../personas/evaluate';
import { fanbaseContext } from '../personas/prompt';
import { PrismaService } from '../prisma.service';
import { StorageReader } from '../storage';

const readConfig = (stored: unknown): SwarmConfig => {
  const parsed = SwarmConfigSchema.safeParse(stored ?? {});
  return parsed.success ? parsed.data : DEFAULT_SWARM_CONFIG;
};

/** At most this many hook frames (the first 3 s) go with each persona run. */
const HOOK_FRAMES = 2;
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

@Injectable()
export class SwarmJobs {
  /** Dossiers are read by every persona run of a candidate: keep the last few. */
  private readonly dossiers = new Map<string, CandidateDossier>();
  private readonly images = new Map<string, Image | null>();

  constructor(
    private readonly prisma: PrismaService,
    private readonly storage: StorageReader,
    private readonly llm: LlmRegistry,
    @InjectPinoLogger(SwarmJobs.name) private readonly logger: PinoLogger,
  ) {}

  // -- swarm.perceive ---------------------------------------------------------------------------

  async perceive(candidateId: string, final: boolean): Promise<void> {
    const c = await this.prisma.candidate.findUnique({
      where: { id: candidateId },
      include: { renderJob: { include: { event: true } } },
    });
    if (!c || c.status !== 'perceiving' || !c.dossierKey) return;
    const config = readConfig(c.renderJob.event.swarmConfig);
    const dossier = await this.dossier(c.dossierKey);
    const prefix = analysisPrefix(c.dossierKey);
    const client = this.llm.role('vision', config.roles);

    const batches = perceptionBatches(dossier.shots);
    const results = await Promise.all(
      batches.map(async (batch) => {
        const frames = new Map<string, Image>();
        if (client.provider.capabilities.images)
          for (const shot of batch)
            for (const f of shot.frames.slice(0, 2)) {
              const image = await this.image(`${prefix}/${f}`);
              if (image) frames.set(f, image);
            }
        try {
          return await perceiveBatch({ client, batch, frames, language: config.language });
        } catch (error) {
          return { error };
        }
      }),
    );
    const failures = results.flatMap((r) => ('error' in r ? [r.error] : []));
    const retryable = failures.some(
      (e) => !(e instanceof AgentFailedError) && !(e instanceof LlmError && !e.retryable),
    );
    // Nothing came back and trying later could help: retry the job; on the last attempt, go on
    // without captions (the timeline still carries the measurements).
    if (failures.length === batches.length && retryable && !final) throw failures[0];
    const perception = results
      .flatMap((r) => ('perception' in r ? r.perception : []))
      .sort((a, b) => a.n - b.n);
    const calls = results.flatMap((r) => ('calls' in r ? r.calls : []));
    const timelineText = renderTimeline({ dossier, perception }, { label: 'A' });
    await this.prisma.candidate.updateMany({
      where: { id: c.id, status: 'perceiving' },
      data: {
        status: 'scoring',
        perception: perception as unknown as Prisma.InputJsonValue,
        timelineText,
      },
    });
    this.logger.info(
      {
        candidateId,
        shots: dossier.shots.length,
        described: perception.length,
        failedBatches: failures.length,
        ...summarizeCalls(calls),
      },
      'candidate perceived',
    );
    if (failures.length)
      this.logger.warn(
        { candidateId, failures: failures.slice(0, 3).map(message) },
        'some shots were not described',
      );
  }

  // -- swarm.editor -----------------------------------------------------------------------------

  async editor(candidateId: string): Promise<void> {
    const c = await this.prisma.candidate.findUnique({
      where: { id: candidateId },
      include: { renderJob: { include: { event: true } } },
    });
    if (!c || c.status !== 'scoring' || c.editorReview) return;
    const config = readConfig(c.renderJob.event.swarmConfig);
    const analysis = await this.analysis(c);
    try {
      const run = await runEditorPass({
        client: this.llm.role('editor', config.roles),
        analysis,
        language: config.language,
        timeline: c.timelineText ?? undefined,
      });
      await this.prisma.candidate.update({
        where: { id: c.id },
        data: {
          editorReview: {
            ...run.review,
            craftScore: run.craftScore,
            calls: run.calls.length,
          } as Prisma.InputJsonValue,
        },
      });
      this.logger.info({ candidateId, craft: run.craftScore, ...run.meta }, 'editor pass done');
    } catch (error) {
      if (error instanceof AgentFailedError) throw new NonRetryableJobError(error.message);
      throw error;
    }
  }

  // -- swarm.evaluate ---------------------------------------------------------------------------

  async evaluate(evaluationId: string, attempt: number, final: boolean): Promise<void> {
    const e = await this.prisma.evaluation.findUnique({
      where: { id: evaluationId },
      include: {
        persona: { include: { personaSet: true } },
        candidate: { include: { renderJob: { include: { event: true } } } },
      },
    });
    if (!e || e.status === 'done' || e.status === 'failed') return;
    const c = e.candidate;
    const config = readConfig(c.renderJob.event.swarmConfig);
    await this.prisma.evaluation.update({ where: { id: e.id }, data: { status: 'running' } });

    const card = PersonaCardSchema.safeParse(e.persona.card);
    if (!card.success) {
      await this.fail(e.id, `invalid persona card: ${card.error.message.slice(0, 300)}`);
      throw new NonRetryableJobError(`persona ${e.persona.key} has an invalid card`);
    }
    const analysis = await this.analysis(c);
    const client = this.llm.role('persona', config.roles);
    const images = client.provider.capabilities.images
      ? await this.hookFrames(c.dossierKey!, analysis.dossier)
      : [];
    const facts = FanbaseFactsSchema.safeParse(e.persona.personaSet.fanbase);
    try {
      const run = await evaluatePersona({
        client,
        persona: { ...card.data, key: e.persona.key, weight: e.persona.weight },
        analysis,
        config,
        fanbase: fanbaseContext(facts.success ? facts.data : null),
        repeat: e.repeatIndex,
        images,
        timeline: c.timelineText ?? undefined,
      });
      const t = taste(run.verdict.criteria, config.criteriaWeights);
      const w = watchPercent(run.verdict.watchedUntilS, analysis.dossier.durationS);
      const last: LlmResult | undefined = run.calls.at(-1);
      await this.prisma.evaluation.update({
        where: { id: e.id },
        data: {
          status: 'done',
          verdict: run.verdict as unknown as Prisma.InputJsonValue,
          anomaly: run.anomaly,
          error: null,
          backendId: last?.backendId ?? null,
          model: last?.model ?? null,
          latencyMs: run.calls.reduce((s, x) => s + x.latencyMs, 0),
          usage: {
            calls: run.calls.length,
            inputTokens: run.meta.usage.inputTokens ?? null,
            outputTokens: run.meta.usage.outputTokens ?? null,
            personaScore:
              Math.round(personaScore({ taste: t, watch: w, share: run.verdict.wouldShare }) * 10) /
              10,
            adjustments: run.adjustments,
          } as Prisma.InputJsonValue,
        },
      });
      this.logger.info(
        {
          evaluationId,
          persona: e.persona.key,
          candidateId: c.id,
          overall: run.verdict.overall,
          attempt,
        },
        'persona verdict',
      );
    } catch (error) {
      if (error instanceof AgentFailedError) {
        await this.fail(e.id, error.message);
        throw new NonRetryableJobError(error.message);
      }
      if (final) await this.fail(e.id, message(error));
      else
        await this.prisma.evaluation.update({
          where: { id: e.id },
          data: { status: 'queued', error: message(error).slice(0, 2000) },
        });
      throw error;
    }
  }

  // -- swarm.aggregate --------------------------------------------------------------------------

  async aggregate(renderJobId: string): Promise<void> {
    const r = await this.prisma.renderJob.findUnique({
      where: { id: renderJobId },
      include: { event: true, candidates: { orderBy: { index: 'asc' } } },
    });
    if (!r) throw new NonRetryableJobError(`render ${renderJobId} does not exist`);
    const config = readConfig(r.event.swarmConfig);
    const live = r.candidates.filter((c) => c.status === 'scoring' || c.status === 'scored');
    if (!live.length) return;
    const evaluations = await this.prisma.evaluation.findMany({
      where: { candidateId: { in: live.map((c) => c.id) } },
      include: { persona: true },
    });
    const personas = new Map(evaluations.map((e) => [e.persona.key, e.persona.weight]));
    const result = aggregateRender({
      candidates: live.map((c) => ({
        id: c.id,
        index: c.index,
        durationS: c.durationS ?? 0,
        craft: craftOf(c.editorReview),
      })),
      personas: [...personas].map(([key, weight]) => ({ key, weight })),
      evaluations: evaluations.map((e) => {
        const verdict = e.status === 'done' ? VerdictSchema.safeParse(e.verdict) : null;
        return {
          candidateId: e.candidateId,
          personaKey: e.persona.key,
          repeat: e.repeatIndex,
          status: e.status,
          verdict: verdict?.success ? verdict.data : null,
          anomaly: e.anomaly,
          error: e.error,
        };
      }),
      config,
    });
    await this.prisma.$transaction(async (tx) => {
      for (const s of result.scores) {
        const data = {
          orgId: r.orgId,
          feo: s.feo,
          absolute: s.absolute,
          relative: s.relative,
          craft: s.craft,
          rank: s.rank,
          criteria: s.criteria ? (s.criteria as Prisma.InputJsonValue) : Prisma.DbNull,
          retention: s.retention,
          hookRetention: s.hookRetention,
          halfLifeS: s.halfLifeS,
          disagreement: s.disagreement,
          shareIntent: s.shareIntent,
          topComments: s.topComments as Prisma.InputJsonValue,
          byPersona: s.byPersona as unknown as Prisma.InputJsonValue,
          computedAt: new Date(),
        };
        await tx.candidateScore.upsert({
          where: { candidateId: s.candidateId },
          create: { candidateId: s.candidateId, ...data },
          update: data,
        });
      }
      await tx.candidate.updateMany({
        where: { id: { in: live.map((c) => c.id) }, status: 'scoring' },
        data: { status: 'scored' },
      });
    });
    this.logger.info(
      {
        renderJobId,
        ranking: result.scores.map((s) => ({
          candidateId: s.candidateId,
          rank: s.rank,
          feo: s.feo,
        })),
        verdicts: result.verdicts,
      },
      'render scored',
    );
  }

  // -- helpers ----------------------------------------------------------------------------------

  private async fail(evaluationId: string, error: string): Promise<void> {
    await this.prisma.evaluation.update({
      where: { id: evaluationId },
      data: { status: 'failed', error: error.slice(0, 2000) },
    });
  }

  private async analysis(c: {
    id: string;
    dossierKey: string | null;
    perception: unknown;
  }): Promise<CandidateAnalysis> {
    if (!c.dossierKey) throw new NonRetryableJobError(`candidate ${c.id} has no dossier`);
    const dossier = await this.dossier(c.dossierKey);
    const perception = z.array(ShotPerceptionSchema).safeParse(c.perception ?? []);
    return { dossier, perception: perception.success ? (perception.data as ShotPerception[]) : [] };
  }

  private async dossier(key: string): Promise<CandidateDossier> {
    const cached = this.dossiers.get(key);
    if (cached) return cached;
    const body = await this.storage.get(key);
    if (!body) throw new NonRetryableJobError(`dossier ${key} is not in the bucket`);
    const parsed = CandidateDossierSchema.safeParse(JSON.parse(body.toString('utf8')));
    if (!parsed.success)
      throw new NonRetryableJobError(
        `invalid dossier ${key}: ${parsed.error.message.slice(0, 400)}`,
      );
    this.dossiers.set(key, parsed.data);
    if (this.dossiers.size > 20) this.dossiers.delete(this.dossiers.keys().next().value!);
    return parsed.data;
  }

  private async image(key: string): Promise<Image | null> {
    if (this.images.has(key)) return this.images.get(key)!;
    const body = await this.storage.get(key);
    const image: Image | null = body
      ? { type: 'image', mime: 'image/jpeg', data: body.toString('base64') }
      : null;
    this.images.set(key, image);
    if (this.images.size > 400) this.images.delete(this.images.keys().next().value!);
    return image;
  }

  /** The first frame of each shot that starts in the first 3 seconds. */
  private async hookFrames(dossierKey: string, dossier: CandidateDossier): Promise<Image[]> {
    const prefix = analysisPrefix(dossierKey);
    const keys = dossier.shots
      .filter((s) => s.start < 3 && s.frames.length)
      .slice(0, HOOK_FRAMES)
      .map((s) => `${prefix}/${s.frames[0]}`);
    const images = await Promise.all(keys.map((k) => this.image(k)));
    return images.filter((i): i is Image => !!i);
  }
}

const analysisPrefix = (dossierKey: string) => dossierKey.replace(/\/dossier\.json$/, '');

function craftOf(review: unknown): number | null {
  const v = (review as { craftScore?: unknown } | null)?.craftScore;
  return typeof v === 'number' ? v : null;
}
