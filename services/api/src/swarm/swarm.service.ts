import { Injectable, type OnModuleInit } from '@nestjs/common';
import {
  CandidateScoreSchema,
  EditorReviewSchema,
  EdlSchema,
  VerdictSchema,
  type CandidateAnalyzeResult,
  type CandidatesResponse,
  type RenderProgress,
  type SwarmConfig,
} from '@omnirecord/contracts';
import { Prisma, type Job } from '@omnirecord/db';
import { randomUUID } from 'node:crypto';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { ApiError, conflict, notFound } from '../common/errors';
import { readSwarmConfig } from '../events/events.service';
import { JobsService, type JobSpec } from '../jobs/jobs.service';
import { eventCorrelation } from '../jobs/lifecycle';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { candidateLetter } from '../renders/rules';
import { storageKeys } from '../storage/keys';
import { StorageService } from '../storage/storage.service';
import {
  STAGE_STATUS,
  checkSwarmStart,
  decideSwarm,
  plannedCalls,
  restartStage,
  scoredPersonas,
  swarmSteps,
  type SwarmNext,
} from './rules';

/** Job refs: candidate-level stages, one persona run, and the render's aggregation. */
export const CANDIDATE_REF = 'candidate';
export const EVALUATION_REF = 'evaluation';
export const SWARM_REF = 'render_swarm';

type Tx = Prisma.TransactionClient;
type Db = PrismaService | Tx;

const OPEN = ['queued', 'running'] as const;

interface Usage {
  calls?: number;
  personaScore?: number;
}
const usageOf = (u: unknown): Usage => (u && typeof u === 'object' ? (u as Usage) : {});

/**
 * The Swarm on the database (docs/SWARM.md §1): starts a run after OmniMix-1 delivers the
 * candidates (or from the Renders screen), and moves it stage by stage as jobs settle:
 * candidate.analyze → swarm.perceive → swarm.editor + P × N × R swarm.evaluate → swarm.aggregate.
 * Every step runs under a row lock on the render, so concurrent signals can't double-spawn.
 */
@Injectable()
export class SwarmService implements OnModuleInit {
  constructor(
    private readonly prisma: PrismaService,
    private readonly storage: StorageService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
    @InjectPinoLogger(SwarmService.name) private readonly logger: PinoLogger,
  ) {}

  onModuleInit(): void {
    for (const ref of [CANDIDATE_REF, EVALUATION_REF, SWARM_REF]) {
      this.jobs.onDone(ref, (job) => this.settled(job));
      this.jobs.onFailed(ref, (job) => this.settled(job));
    }
  }

  /**
   * Start (or restart) scoring a completed render. Work already stored is reused: a candidate
   * with a dossier skips the analysis, one with a timeline skips perception. Previous verdicts and
   * scores are replaced. `auto` runs log instead of throwing when the render can't be scored.
   */
  async start(
    renderId: string,
    opts: { orgId?: string; userId?: string; mode: 'auto' | 'manual' },
  ): Promise<boolean> {
    const r = await this.prisma.renderJob.findFirst({
      where: { id: renderId, ...(opts.orgId ? { orgId: opts.orgId } : {}) },
      include: { event: true, candidates: { orderBy: { index: 'asc' } } },
    });
    if (!r) throw notFound('This render');
    const config = readSwarmConfig(r.event.swarmConfig);
    const personas = await this.personasFor(this.prisma, r.orgId, r.eventId, config);
    const usable: typeof r.candidates = [];
    for (const c of r.candidates) {
      if (c.status === 'expected') continue;
      if (c.status === 'failed' && !(await this.exists(c.storageKey))) continue;
      usable.push(c);
    }
    const busy =
      r.candidates.some((c) => c.status === 'analyzing' || c.status === 'perceiving') ||
      (await this.prisma.evaluation.count({
        where: { candidate: { renderJobId: r.id }, status: { in: [...OPEN] } },
      })) > 0 ||
      (await this.prisma.job.count({
        where: { type: 'swarm.aggregate', refId: r.id, status: { in: [...OPEN] } },
      })) > 0;
    const check = checkSwarmStart({
      renderStatus: r.status,
      eventStatus: r.event.status,
      candidates: usable.length,
      personas: personas.length,
      busy,
      plannedCalls: plannedCalls(usable.length, personas.length, config.repeats),
      maxLlmCalls: config.maxLlmCalls,
    });
    if (!check.ok) {
      if (opts.mode === 'auto') {
        this.logger.warn(
          { renderId, eventId: r.eventId, code: check.code },
          'the Swarm did not start after the render',
        );
        return false;
      }
      throw new ApiError(check.status, check.code, check.message);
    }

    const edls = new Map<string, boolean>();
    for (const c of usable)
      if (restartStage(c) === 'analyze') edls.set(c.id, await this.exists(c.edlKey));

    const ids = r.candidates.map((c) => c.id);
    const created = await this.prisma.$transaction(async (tx) => {
      await this.lock(tx, r.id);
      await tx.candidateScore.deleteMany({ where: { candidateId: { in: ids } } });
      await tx.evaluation.deleteMany({ where: { candidateId: { in: ids } } });
      const jobs: Job[] = [];
      for (const c of usable) {
        const stage = restartStage(c);
        await tx.candidate.update({
          where: { id: c.id },
          data: { status: STAGE_STATUS[stage], editorReview: Prisma.DbNull },
        });
        if (stage === 'analyze')
          jobs.push(
            await this.jobs.create(
              tx,
              this.candidateJob(r, c.id, 'candidate.analyze', {
                candidateId: c.id,
                videoKey: c.storageKey,
                ...(edls.get(c.id) ? { edlKey: c.edlKey } : {}),
                outputPrefix: storageKeys.candidateAnalysis(r.orgId, r.eventId, r.id, c.id),
              }),
            ),
          );
        if (stage === 'perceive')
          jobs.push(
            await this.jobs.create(
              tx,
              this.candidateJob(r, c.id, 'swarm.perceive', { candidateId: c.id }),
            ),
          );
      }
      await tx.event.updateMany({
        where: { id: r.eventId, status: { in: ['scoring', 'review', 'failed'] } },
        data: { status: 'scoring' },
      });
      await tx.auditLog.create({
        data: {
          orgId: r.orgId,
          actorId: opts.userId ?? null,
          action: 'swarm.started',
          entity: 'render_job',
          entityId: r.id,
          data: { mode: opts.mode, candidates: usable.length, personas: personas.length },
        },
      });
      return jobs;
    });
    for (const job of created) await this.jobs.publish(job);
    this.logger.info(
      { renderId, eventId: r.eventId, mode: opts.mode, candidates: usable.length },
      'the Swarm started',
    );
    this.live.emit(r.orgId, r.eventId, ['event', 'renders', 'jobs']);
    if (!created.length) await this.advance(r.id);
    return true;
  }

  /** Whether a completed render has persona runs that failed (what a bare Retry means then). */
  async hasFailedVerdicts(orgId: string, renderId: string): Promise<boolean> {
    const n = await this.prisma.evaluation.count({
      where: { orgId, status: 'failed', candidate: { renderJobId: renderId } },
    });
    return n > 0;
  }

  /** Requeue failed persona runs (all, or one cell's); the render is scored again once they settle. */
  async retryFailed(
    orgId: string,
    renderId: string,
    cell?: { personaKey?: string; candidateId?: string },
  ): Promise<void> {
    const render = await this.prisma.renderJob.findFirst({
      where: { id: renderId, orgId },
      include: { event: true },
    });
    if (!render) throw notFound('This render');
    if (render.event.status === 'completed')
      throw conflict('winner_picked', 'A winner was already picked for this event.');
    const failed = await this.prisma.evaluation.findMany({
      where: {
        orgId,
        status: 'failed',
        candidate: { renderJobId: renderId },
        ...(cell?.candidateId ? { candidateId: cell.candidateId } : {}),
        ...(cell?.personaKey ? { persona: { key: cell.personaKey } } : {}),
      },
      select: { id: true },
    });
    if (!failed.length)
      throw conflict('verdict_not_failed', 'There is no failed verdict to retry.');
    const jobs = await this.prisma.$transaction(async (tx) => {
      await this.lock(tx, render.id);
      await tx.evaluation.updateMany({
        where: { id: { in: failed.map((e) => e.id) }, status: 'failed' },
        data: { status: 'queued', error: null, verdict: Prisma.DbNull },
      });
      await tx.candidateScore.deleteMany({ where: { candidate: { renderJobId: render.id } } });
      await tx.candidate.updateMany({
        where: { renderJobId: render.id, status: 'scored' },
        data: { status: 'scoring' },
      });
      await tx.event.updateMany({
        where: { id: render.eventId, status: { in: ['review', 'failed'] } },
        data: { status: 'scoring' },
      });
      const created: Job[] = [];
      for (const e of failed)
        created.push(await this.jobs.create(tx, this.evaluationJob(render, e.id)));
      return created;
    });
    for (const job of jobs) await this.jobs.publish(job);
    this.live.emit(orgId, render.eventId, ['event', 'renders', 'jobs']);
  }

  /** The analyzer's candidate.analyze result. */
  async applyAnalysis(message: {
    jobId: string;
    attempt: number;
    result: CandidateAnalyzeResult;
  }): Promise<void> {
    const job = await this.jobs.find(message.jobId);
    const candidateId = message.result.candidateId ?? job?.refId ?? null;
    const c = candidateId
      ? await this.prisma.candidate.findUnique({
          where: { id: candidateId },
          include: { renderJob: true },
        })
      : null;
    if (message.result.status === 'failed') {
      if (c?.status === 'analyzing')
        await this.prisma.candidate.update({ where: { id: c.id }, data: { status: 'failed' } });
      await this.jobs.finish(
        message.jobId,
        { ok: false, error: `${message.result.code}: ${message.result.message}` },
        message.attempt,
      );
      return;
    }
    if (c?.status === 'analyzing') {
      const perceive = await this.prisma.$transaction(async (tx) => {
        await tx.candidate.update({
          where: { id: c.id },
          data: {
            status: 'perceiving',
            dossierKey: message.result.status === 'analyzed' ? message.result.dossierKey : null,
            perception: Prisma.DbNull,
            timelineText: null,
          },
        });
        return this.jobs.create(
          tx,
          this.candidateJob(c.renderJob, c.id, 'swarm.perceive', { candidateId: c.id }),
        );
      });
      await this.jobs.publish(perceive);
      this.live.emit(c.orgId, c.renderJob.eventId, ['renders']);
    }
    await this.jobs.finish(message.jobId, { ok: true }, message.attempt);
  }

  /** A swarm job settled: record failures on its row, then move the run on. */
  private async settled(job: Job): Promise<void> {
    if (!job.refId) return;
    let renderId: string | null = null;
    if (job.refType === SWARM_REF) renderId = job.refId;
    if (job.refType === CANDIDATE_REF) {
      const c = await this.prisma.candidate.findUnique({ where: { id: job.refId } });
      renderId = c?.renderJobId ?? null;
      const stuck =
        (job.type === 'candidate.analyze' && c?.status === 'analyzing') ||
        (job.type === 'swarm.perceive' && c?.status === 'perceiving');
      if (job.status === 'failed' && c && stuck)
        await this.prisma.candidate.update({ where: { id: c.id }, data: { status: 'failed' } });
    }
    if (job.refType === EVALUATION_REF) {
      const e = await this.prisma.evaluation.findUnique({
        where: { id: job.refId },
        include: { candidate: true },
      });
      renderId = e?.candidate.renderJobId ?? null;
      if (job.status === 'failed' && e && e.status !== 'done' && e.status !== 'failed')
        await this.prisma.evaluation.update({
          where: { id: e.id },
          data: { status: 'failed', error: (job.lastError ?? 'failed').slice(0, 2000) },
        });
    }
    if (renderId) await this.advance(renderId);
  }

  /** Decide and act on the run's next step, under the render's row lock. */
  async advance(renderId: string): Promise<SwarmNext | null> {
    const outcome = await this.prisma.$transaction(async (tx) => {
      await this.lock(tx, renderId);
      const r = await tx.renderJob.findUnique({
        where: { id: renderId },
        include: { event: true, candidates: { orderBy: { index: 'asc' } } },
      });
      if (!r || r.status !== 'completed') return null;
      const config = readSwarmConfig(r.event.swarmConfig);
      const state = await this.state(tx, r.id, r.candidates, config);
      const next = decideSwarm(state);
      const jobs: Job[] = [];
      if (next.kind === 'spawn') {
        const personas = await this.personasFor(tx, r.orgId, r.eventId, config);
        const live = r.candidates.filter((c) => c.status === 'scoring');
        const rows = live.flatMap((c) =>
          personas.flatMap((p) =>
            Array.from({ length: config.repeats }, (_, repeatIndex) => ({
              id: randomUUID(),
              orgId: r.orgId,
              candidateId: c.id,
              personaId: p.id,
              repeatIndex,
            })),
          ),
        );
        if (rows.length) await tx.evaluation.createMany({ data: rows });
        for (const c of live)
          jobs.push(
            await this.jobs.create(
              tx,
              this.candidateJob(r, c.id, 'swarm.editor', { candidateId: c.id }),
            ),
          );
        for (const e of rows) jobs.push(await this.jobs.create(tx, this.evaluationJob(r, e.id)));
        if (!rows.length) {
          await tx.event.updateMany({
            where: { id: r.eventId, status: 'scoring' },
            data: { status: 'failed' },
          });
        }
      }
      if (next.kind === 'aggregate')
        jobs.push(
          await this.jobs.create(tx, {
            type: 'swarm.aggregate',
            orgId: r.orgId,
            refType: SWARM_REF,
            refId: r.id,
            correlationId: eventCorrelation(r.eventId),
            payload: { renderJobId: r.id },
          }),
        );
      if (next.kind === 'done')
        await tx.event.updateMany({
          where: { id: r.eventId, status: 'scoring' },
          data: { status: 'review' },
        });
      if (next.kind === 'no_candidates')
        await tx.event.updateMany({
          where: { id: r.eventId, status: 'scoring' },
          data: { status: 'failed' },
        });
      return { r, next, jobs };
    });
    if (!outcome) return null;
    for (const job of outcome.jobs) await this.jobs.publish(job);
    if (outcome.next.kind !== 'wait')
      this.logger.info(
        {
          renderId,
          eventId: outcome.r.eventId,
          next: outcome.next.kind,
          jobs: outcome.jobs.length,
        },
        'swarm step',
      );
    this.live.emit(outcome.r.orgId, outcome.r.eventId, [
      'renders',
      ...(outcome.next.kind === 'done' || outcome.next.kind === 'no_candidates'
        ? (['event'] as const)
        : []),
    ]);
    return outcome.next;
  }

  /** The Swarm steps and the swarm block of the render progress (Renders screen). */
  async view(r: {
    id: string;
    orgId: string;
    eventId: string;
    status: string;
    candidates: Array<{
      id: string;
      status:
        'expected' | 'received' | 'analyzing' | 'perceiving' | 'scoring' | 'scored' | 'failed';
      dossierKey: string | null;
      timelineText: string | null;
      editorReview: unknown;
    }>;
    config: SwarmConfig;
  }): Promise<{
    steps: RenderProgress['steps'];
    swarm: RenderProgress['swarm'];
    personas: RenderProgress['personas'];
  }> {
    const ids = r.candidates.map((c) => c.id);
    const [evaluations, stageJobs, state] = await Promise.all([
      this.prisma.evaluation.findMany({
        where: { candidateId: { in: ids } },
        include: { persona: { select: { key: true, name: true, weight: true } } },
        orderBy: [{ updatedAt: 'desc' }],
      }),
      this.prisma.job.findMany({
        where: { type: { in: ['candidate.analyze', 'swarm.perceive'] }, refId: { in: ids } },
        orderBy: { createdAt: 'desc' },
        take: 200,
      }),
      this.state(this.prisma, r.id, r.candidates, r.config),
    ]);
    const completed = r.status === 'completed';
    const next = completed ? decideSwarm(state) : null;
    const steps = swarmSteps({
      renderCompleted: completed,
      candidates: r.candidates,
      evaluations,
      analyzeJobs: latestPerRef(stageJobs.filter((j) => j.type === 'candidate.analyze')),
      perceiveJobs: latestPerRef(stageJobs.filter((j) => j.type === 'swarm.perceive')),
      lastAggregate: state.lastAggregate,
      next,
    });
    const cells = new Map<string, RenderProgress['swarm']['cells'][number]>();
    for (const e of [...evaluations].sort((a, b) => a.repeatIndex - b.repeatIndex)) {
      const k = `${e.persona.key}:${e.candidateId}`;
      const cell = cells.get(k) ?? {
        personaKey: e.persona.key,
        candidateId: e.candidateId,
        repeats: [],
      };
      cell.repeats.push({
        status: e.status,
        personaScore: usageOf(e.usage).personaScore ?? null,
        anomaly: e.anomaly,
        error: e.error,
      });
      cells.set(k, cell);
    }
    const latest = evaluations
      .filter((e) => e.status === 'done')
      .slice(0, 8)
      .flatMap((e) => {
        const v = VerdictSchema.safeParse(e.verdict);
        if (!v.success) return [];
        return [
          {
            id: e.id,
            personaKey: e.persona.key,
            candidateId: e.candidateId,
            comment: v.data.comment,
            why: v.data.why,
            watchedUntilS: v.data.watchedUntilS,
            personaScore: Math.round(usageOf(e.usage).personaScore ?? v.data.overall),
            anomaly: e.anomaly,
            at: e.updatedAt.toISOString(),
          },
        ];
      });
    const editorCalls = r.candidates.reduce(
      (s, c) => s + (usageOf(c.editorReview).calls ?? (c.editorReview ? 1 : 0)),
      0,
    );
    const used = evaluations.reduce((s, e) => s + (usageOf(e.usage).calls ?? 0), 0) + editorCalls;
    return {
      personas: await this.renderPersonas(r.orgId, r.eventId, r.config, evaluations),
      steps,
      swarm: {
        total: evaluations.length,
        done: evaluations.filter((e) => e.status === 'done').length,
        failed: evaluations.filter((e) => e.status === 'failed').length,
        running: evaluations.filter((e) => e.status === 'running').length,
        quorum: r.config.quorum,
        llmCalls: { used, max: r.config.maxLlmCalls },
        budgetReached: used >= r.config.maxLlmCalls,
        cells: [...cells.values()],
        latest,
      },
    };
  }

  /** The Results screen: candidates ordered by rank, with their scores and verdicts. */
  async results(orgId: string, renderId: string): Promise<CandidatesResponse> {
    const r = await this.prisma.renderJob.findFirst({
      where: { id: renderId, orgId },
      include: {
        event: true,
        candidates: { include: { score: true }, orderBy: { index: 'asc' } },
      },
    });
    if (!r) throw notFound('This render');
    const config = readSwarmConfig(r.event.swarmConfig);
    const ids = r.candidates.map((c) => c.id);
    const evaluations = await this.prisma.evaluation.findMany({
      where: { candidateId: { in: ids } },
      select: {
        status: true,
        usage: true,
        persona: { select: { key: true, name: true, weight: true } },
      },
    });
    const personas = await this.renderPersonas(orgId, r.eventId, config, evaluations);
    const live = r.candidates.filter((c) => c.status !== 'expected' && c.status !== 'failed');
    const ranked = [...live].sort(
      (a, b) => (a.score?.rank ?? 1e6 + a.index) - (b.score?.rank ?? 1e6 + b.index),
    );
    const candidates = await Promise.all(
      ranked.map(async (c, i) => {
        const score = c.score ? CandidateScoreSchema.safeParse(this.scoreRow(c.score)) : null;
        const s = score?.success ? score.data : null;
        const review = EditorReviewSchema.safeParse(c.editorReview);
        const credits = await this.creditList(orgId, c.edlKey).catch(() => null);
        return {
          id: c.id,
          letter: candidateLetter(c.index),
          rank: s?.rank ?? i + 1,
          status: c.status,
          durationS: c.durationS ?? 0,
          posterUrl: await this.posterUrl(c.dossierKey),
          feo: s?.feo ?? null,
          absolute: s?.absolute ?? null,
          relative: s?.relative ?? null,
          craft: s?.craft ?? null,
          shareIntent: s?.shareIntent ?? null,
          criteria: s?.criteria ?? null,
          retention: s?.retention ?? [],
          hookRetention: s?.hookRetention ?? null,
          halfLifeS: s?.halfLifeS ?? null,
          disagreement: s?.disagreement ?? null,
          editorNote: review.success ? review.data.notes : null,
          byPersona: s?.byPersona ?? [],
          credits: { fans: credits?.fans.length ?? 0, clips: credits?.clips ?? 0 },
        };
      }),
    );
    const used =
      evaluations.reduce((sum, e) => sum + (usageOf(e.usage).calls ?? 0), 0) +
      r.candidates.filter((c) => c.editorReview).length;
    return {
      renderId: r.id,
      topK: config.topK,
      quorum: config.quorum,
      verdicts: {
        total: evaluations.length,
        done: evaluations.filter((e) => e.status === 'done').length,
        failed: evaluations.filter((e) => e.status === 'failed').length,
      },
      llmCalls: { used, max: config.maxLlmCalls },
      budgetReached: used >= config.maxLlmCalls,
      personas,
      candidates,
    };
  }

  /** Fans whose clips appear in a candidate, from its EDL. */
  async credits(orgId: string, candidateId: string) {
    const c = await this.prisma.candidate.findFirst({ where: { id: candidateId, orgId } });
    if (!c) throw notFound('This candidate');
    const list = await this.creditList(orgId, c.edlKey);
    return { candidateId: c.id, clips: list.clips, fans: list.fans };
  }

  /** Pick the winner: the event is completed. */
  async select(orgId: string, eventId: string, candidateId: string, userId: string) {
    const c = await this.prisma.candidate.findFirst({
      where: { id: candidateId, orgId, renderJob: { eventId } },
    });
    if (!c) throw notFound('This candidate');
    if (c.status !== 'scored')
      throw new ApiError(422, 'candidate_not_scored', 'Pick a candidate the Swarm has scored.');
    const selectedAt = new Date();
    await this.prisma.$transaction(async (tx) => {
      const won = await tx.event.updateMany({
        where: { id: eventId, orgId, status: 'review' },
        data: {
          status: 'completed',
          selectedCandidateId: c.id,
          selectedById: userId,
          selectedAt,
        },
      });
      if (won.count !== 1)
        throw conflict('event_not_in_review', 'This event is not waiting for a pick.');
      await tx.auditLog.create({
        data: {
          orgId,
          actorId: userId,
          action: 'candidate.selected',
          entity: 'candidate',
          entityId: c.id,
        },
      });
    });
    this.live.emit(orgId, eventId, ['event', 'renders']);
    return { eventId, candidateId: c.id, selectedAt: selectedAt.toISOString() };
  }

  private async creditList(orgId: string, edlKey: string) {
    const text = this.storage.configured ? await this.storage.getText(edlKey) : null;
    const edl = text ? EdlSchema.safeParse(JSON.parse(text)) : null;
    if (!edl?.success) return { clips: 0, fans: [] as Array<{ name: string; clipCount: number }> };
    const clipIds = [
      ...new Set(
        edl.data.shots
          .map((s) => s.clipId)
          .filter((id): id is string => !!id && /^[0-9a-f-]{36}$/i.test(id)),
      ),
    ];
    const clips = await this.prisma.clip.findMany({
      where: { orgId, id: { in: clipIds } },
      select: { submission: { select: { contributors: { select: { name: true } } } } },
    });
    const byName = new Map<string, number>();
    for (const clip of clips)
      for (const p of clip.submission.contributors)
        byName.set(p.name, (byName.get(p.name) ?? 0) + 1);
    return {
      clips: clipIds.length,
      fans: [...byName].map(([name, clipCount]) => ({ name, clipCount })),
    };
  }

  private async posterUrl(dossierKey: string | null): Promise<string | null> {
    if (!dossierKey || !this.storage.configured) return null;
    const key = dossierKey.replace(/dossier\.json$/, 'poster.jpg');
    return (await this.storage.presignGet(key)).url;
  }

  private scoreRow(s: {
    candidateId: string;
    feo: number | null;
    absolute: number | null;
    relative: number | null;
    craft: number | null;
    rank: number;
    criteria: unknown;
    retention: unknown;
    hookRetention: number | null;
    halfLifeS: number | null;
    disagreement: number | null;
    shareIntent: number | null;
    topComments: unknown;
    byPersona: unknown;
  }) {
    return {
      candidateId: s.candidateId,
      rank: s.rank,
      feo: s.feo,
      absolute: s.absolute,
      relative: s.relative,
      craft: s.craft,
      shareIntent: s.shareIntent,
      criteria: s.criteria ?? null,
      retention: s.retention,
      hookRetention: s.hookRetention,
      halfLifeS: s.halfLifeS,
      disagreement: s.disagreement,
      polarizing: (s.disagreement ?? 0) > 20,
      topComments: s.topComments,
      byPersona: s.byPersona,
    };
  }

  private async state(
    db: Db,
    renderId: string,
    candidates: Array<{
      id: string;
      status: Parameters<typeof decideSwarm>[0]['candidates'][number]['status'];
    }>,
    config: SwarmConfig,
  ) {
    const ids = candidates.map((c) => c.id);
    const evaluations = await db.evaluation.findMany({
      where: { candidateId: { in: ids } },
      select: { status: true, createdAt: true, updatedAt: true },
    });
    const runStart = evaluations.length
      ? new Date(Math.min(...evaluations.map((e) => e.createdAt.getTime())))
      : null;
    const editorJobs = runStart
      ? await db.job.findMany({
          where: { type: 'swarm.editor', refId: { in: ids }, createdAt: { gte: runStart } },
          select: { status: true },
        })
      : [];
    const lastAggregate = await db.job.findFirst({
      where: { type: 'swarm.aggregate', refId: renderId },
      orderBy: { createdAt: 'desc' },
      select: { status: true, createdAt: true, finishedAt: true, lastError: true },
    });
    const settledAt = evaluations
      .filter((e) => e.status === 'done' || e.status === 'failed')
      .map((e) => e.updatedAt.getTime());
    return {
      candidates,
      evaluations,
      editorJobs,
      lastAggregate,
      lastVerdictAt: settledAt.length ? new Date(Math.max(...settledAt)) : null,
      quorum: config.quorum,
    };
  }

  /** A render's verdicts name the personas they scored; before any, the ones the next run would. */
  private async renderPersonas(
    orgId: string,
    eventId: string,
    config: SwarmConfig,
    evaluations: Array<{ persona: { key: string; name: string; weight: number } }>,
  ) {
    const scored = scoredPersonas(evaluations);
    if (scored.length) return scored;
    const next = await this.personasFor(this.prisma, orgId, eventId, config);
    return next.map((p) => ({ key: p.key, name: p.name, weight: p.weight }));
  }

  private personasFor(db: Db, orgId: string, eventId: string, config: SwarmConfig) {
    return db.persona.findMany({
      where: { orgId, enabled: true, personaSet: { eventId, active: true } },
      orderBy: [{ weight: 'desc' }, { key: 'asc' }],
      take: config.personaCount,
    });
  }

  private async exists(key: string): Promise<boolean> {
    if (!this.storage.configured) return false;
    return !!(await this.storage.head(key).catch(() => null))?.sizeBytes;
  }

  private async lock(tx: Tx, renderId: string): Promise<void> {
    await tx.$queryRaw`SELECT id FROM render_jobs WHERE id = ${renderId}::uuid FOR UPDATE`;
  }

  private candidateJob(
    r: { orgId: string; eventId: string },
    candidateId: string,
    type: 'candidate.analyze' | 'swarm.perceive' | 'swarm.editor',
    payload: Record<string, unknown>,
  ): JobSpec {
    return {
      type,
      orgId: r.orgId,
      refType: CANDIDATE_REF,
      refId: candidateId,
      correlationId: eventCorrelation(r.eventId),
      payload,
    };
  }

  private evaluationJob(r: { orgId: string; eventId: string }, evaluationId: string): JobSpec {
    return {
      type: 'swarm.evaluate',
      orgId: r.orgId,
      refType: EVALUATION_REF,
      refId: evaluationId,
      correlationId: eventCorrelation(r.eventId),
      payload: { evaluationId },
    };
  }
}

/** The newest job per candidate (a restarted run leaves older rows behind). */
function latestPerRef<T extends { refId: string | null; createdAt: Date }>(rows: T[]): T[] {
  const seen = new Map<string, T>();
  for (const j of rows) {
    const k = j.refId ?? '';
    const prev = seen.get(k);
    if (!prev || prev.createdAt < j.createdAt) seen.set(k, j);
  }
  return [...seen.values()];
}
