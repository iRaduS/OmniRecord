import { Injectable, type OnModuleInit } from '@nestjs/common';
import {
  CONTRACT_VERSION,
  DEFAULT_PERSONAS,
  FanbaseFactsSchema,
  IngestionRequestSchema,
  PersonaCardSchema,
  artistLinksFromHandles,
  hasArtistLinks,
  normalizeWeights,
  type PatchPersonaBodySchema,
  type Persona,
  type PersonaCard,
  type PersonasResponse,
} from '@omnirecord/contracts';
import type { Prisma } from '@omnirecord/db';
import { randomUUID } from 'node:crypto';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import type { z } from 'zod';
import { conflict, notFound, unprocessable } from '../common/errors';
import { displayPersonaStatus, readSwarmConfig } from '../events/events.service';
import { eventCorrelation } from '../jobs/lifecycle';
import { JobsService } from '../jobs/jobs.service';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import {
  INGESTION_IN_FLIGHT,
  INGESTION_STUCK_AFTER_MS,
  decideIngestionFailure,
  type IngestionOutcome,
} from '../results/ingestion';

type Tx = Prisma.TransactionClient;
const REF_TYPE = 'ingestion_request';

@Injectable()
export class PersonasService implements OnModuleInit {
  constructor(
    private readonly prisma: PrismaService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
    @InjectPinoLogger(PersonasService.name) private readonly logger: PinoLogger,
  ) {}

  onModuleInit(): void {
    this.jobs.onRunning(REF_TYPE, async (job) => {
      await this.prisma.ingestionRequest.updateMany({
        where: { id: job.refId!, status: { in: ['queued', 'requested'] } },
        data: { status: 'running' },
      });
    });
    // The job died without a result (dead-lettered): same as a failed ingestion.
    this.jobs.onFailed(REF_TYPE, (job) =>
      this.applyFailure(job.refId!, {
        code: 'job_failed',
        message: job.lastError ?? 'The ingestion job failed.',
      }),
    );
  }

  async get(orgId: string, eventId: string): Promise<PersonasResponse> {
    const event = await this.prisma.event.findFirst({
      where: { id: eventId, orgId },
      select: { personaStatus: true },
    });
    if (!event) throw notFound('This event');
    const [set, request] = await Promise.all([
      this.prisma.personaSet.findFirst({
        where: { eventId, orgId, active: true },
        include: { personas: { orderBy: [{ weight: 'desc' }, { key: 'asc' }] } },
      }),
      this.latestRequest(orgId, eventId),
    ]);
    const facts = set?.fanbase ? FanbaseFactsSchema.safeParse(set.fanbase) : null;
    const error = request?.error as { code?: string; message?: string } | null | undefined;
    return {
      status: displayPersonaStatus(event.personaStatus, !!request, !!set),
      // By share of the fan base, which never changes, so cards keep their place while weights move.
      personas: set
        ? set.personas
            .flatMap((p) => toPersona(p))
            .sort((a, b) => (b.fanShare ?? 0) - (a.fanShare ?? 0) || a.key.localeCompare(b.key))
        : [],
      facts: facts?.success ? facts.data : null,
      source: set?.source ?? null,
      request: request
        ? {
            id: request.id,
            status: request.status,
            requestedAt: request.requestedAt.toISOString(),
            completedAt: request.completedAt?.toISOString() ?? null,
            error:
              request.status === 'failed'
                ? {
                    code: error?.code ?? 'failed',
                    message: error?.message ?? 'Ingestion failed without a reason.',
                  }
                : null,
          }
        : null,
    };
  }

  /**
   * The Personas button: records an ingestion request, sets the event's personas to pending and
   * enqueues `ingestion.request` with the artist's links (IngestionRequestSchema, no callbackUrl).
   */
  async start(orgId: string, eventId: string, userId: string): Promise<PersonasResponse> {
    const event = await this.prisma.event.findFirst({
      where: { id: eventId, orgId },
      include: { artist: true },
    });
    if (!event) throw notFound('This event');
    const links = artistLinksFromHandles(event.artist.handles);
    if (!hasArtistLinks(links))
      throw unprocessable(
        'artist_links_required',
        "Add the artist's YouTube, Instagram or TikTok link first. The personas are built from those profiles.",
      );
    const latest = await this.latestRequest(orgId, eventId);
    if (
      latest &&
      (INGESTION_IN_FLIGHT as readonly string[]).includes(latest.status) &&
      Date.now() - latest.requestedAt.getTime() < INGESTION_STUCK_AFTER_MS
    )
      throw conflict(
        'ingestion_in_progress',
        'The personas are already being built. They appear here when ingestion finishes.',
      );

    const config = readSwarmConfig(event.swarmConfig);
    const requestId = randomUUID();
    const handles = Object.fromEntries(Object.entries(links).filter(([, v]) => !!v));
    const payload = IngestionRequestSchema.parse({
      contractVersion: CONTRACT_VERSION,
      requestId,
      event: {
        id: event.id,
        title: event.title,
        ...(event.startsAt ? { date: event.startsAt.toISOString().slice(0, 10) } : {}),
        ...(event.city ? { city: event.city } : {}),
      },
      artist: { name: event.artist.name, handles },
      personaCount: config.personaCount,
      language: config.language,
    });

    const job = await this.prisma.$transaction(async (tx) => {
      await tx.ingestionRequest.create({
        data: { id: requestId, orgId, eventId, status: 'queued' },
      });
      await tx.event.update({ where: { id: eventId }, data: { personaStatus: 'pending' } });
      await tx.auditLog.create({
        data: {
          orgId,
          actorId: userId,
          action: 'ingestion.requested',
          entity: 'event',
          entityId: eventId,
          data: { requestId },
        },
      });
      return this.jobs.create(tx, {
        type: 'ingestion.request',
        orgId,
        refType: REF_TYPE,
        refId: requestId,
        correlationId: eventCorrelation(eventId),
        payload,
      });
    });
    if (await this.jobs.publish(job))
      await this.prisma.ingestionRequest.updateMany({
        where: { id: requestId, status: 'queued' },
        data: { status: 'requested' },
      });
    this.logger.info(
      { eventId, requestId, jobId: job.id, correlationId: job.correlationId },
      'ingestion requested',
    );
    this.live.emit(orgId, eventId, ['personas', 'event']);
    return this.get(orgId, eventId);
  }

  async patchPersona(
    orgId: string,
    personaId: string,
    body: z.output<typeof PatchPersonaBodySchema>,
  ): Promise<Persona> {
    const row = await this.prisma.persona.findFirst({ where: { id: personaId, orgId } });
    if (!row) throw notFound('This persona');
    const updated = await this.prisma.persona.update({
      where: { id: row.id },
      data: { enabled: body.enabled, weight: body.weight },
    });
    const [persona] = toPersona(updated);
    if (!persona) throw notFound('This persona');
    return persona;
  }

  /** A ready result becomes the event's active persona set. Idempotent per request. */
  async applyResult(outcome: IngestionOutcome): Promise<void> {
    if (outcome.kind === 'failed') {
      const requestId = outcome.requestId ?? (await this.jobs.find(outcome.jobId))?.refId ?? null;
      if (requestId)
        await this.applyFailure(requestId, {
          code: outcome.error.code,
          message: outcome.error.message,
        });
      await this.jobs.finish(
        outcome.jobId,
        { ok: false, error: `${outcome.error.code}: ${outcome.error.message}` },
        outcome.attempt,
      );
      return;
    }
    const req = await this.prisma.ingestionRequest.findUnique({ where: { id: outcome.requestId } });
    if (!req) {
      this.logger.warn({ requestId: outcome.requestId }, 'ingestion result for an unknown request');
      return;
    }
    if (req.status !== 'completed' && req.status !== 'failed') {
      const isLatest = (await this.latestRequest(req.orgId, req.eventId))?.id === req.id;
      await this.prisma.$transaction(async (tx) => {
        if (isLatest) {
          await this.activateSet(tx, req.orgId, req.eventId, {
            source: 'ingestion',
            ingestionRequestId: req.id,
            fanbase: outcome.fanbase,
            cards: outcome.personas,
          });
          await tx.event.update({ where: { id: req.eventId }, data: { personaStatus: 'ready' } });
        }
        await tx.ingestionRequest.update({
          where: { id: req.id },
          data: { status: 'completed', completedAt: new Date(), error: undefined },
        });
      });
      this.logger.info(
        { eventId: req.eventId, requestId: req.id, personas: outcome.personas.length, isLatest },
        'personas received',
      );
      this.live.emit(
        req.orgId,
        req.eventId,
        ['personas', 'event'],
        isLatest ? { kind: 'personas_ready' } : undefined,
      );
    }
    await this.jobs.finish(outcome.jobId, { ok: true }, outcome.attempt);
  }

  /** Marks the request failed; keeps an existing set, or falls back to the bundled one. */
  async applyFailure(requestId: string, error: { code: string; message: string }): Promise<void> {
    const req = await this.prisma.ingestionRequest.findUnique({ where: { id: requestId } });
    if (!req || req.status === 'completed' || req.status === 'failed') return;
    const event = await this.prisma.event.findUnique({ where: { id: req.eventId } });
    if (!event) return;
    const isLatest = (await this.latestRequest(req.orgId, req.eventId))?.id === req.id;
    const active = await this.prisma.personaSet.findFirst({
      where: { eventId: req.eventId, active: true },
      select: { source: true },
    });
    const decision = decideIngestionFailure({
      activeSource: active?.source ?? null,
      allowFallback: readSwarmConfig(event.swarmConfig).allowFallbackPersonas,
    });
    await this.prisma.$transaction(async (tx) => {
      await tx.ingestionRequest.update({
        where: { id: req.id },
        data: { status: 'failed', completedAt: new Date(), error },
      });
      if (!isLatest) return;
      if (decision.action === 'keep') {
        await tx.event.update({
          where: { id: event.id },
          data: { personaStatus: decision.status },
        });
      } else if (decision.action === 'fallback') {
        await this.activateSet(tx, req.orgId, req.eventId, {
          source: 'fallback',
          ingestionRequestId: req.id,
          fanbase: null,
          cards: [...DEFAULT_PERSONAS],
        });
        await tx.event.update({ where: { id: event.id }, data: { personaStatus: 'fallback' } });
      } else {
        await tx.event.update({ where: { id: event.id }, data: { personaStatus: 'failed' } });
      }
    });
    this.logger.warn(
      { eventId: req.eventId, requestId, code: error.code, action: decision.action },
      'ingestion failed',
    );
    this.live.emit(req.orgId, req.eventId, ['personas', 'event']);
  }

  private latestRequest(orgId: string, eventId: string) {
    return this.prisma.ingestionRequest.findFirst({
      where: { orgId, eventId },
      orderBy: { requestedAt: 'desc' },
    });
  }

  private async activateSet(
    tx: Tx,
    orgId: string,
    eventId: string,
    set: {
      source: 'ingestion' | 'fallback';
      ingestionRequestId: string;
      fanbase: unknown;
      cards: PersonaCard[];
    },
  ): Promise<void> {
    const seen = new Set<string>();
    const cards = normalizeWeights(set.cards.filter((c) => !seen.has(c.key) && seen.add(c.key)));
    await tx.personaSet.updateMany({ where: { eventId, active: true }, data: { active: false } });
    await tx.personaSet.create({
      data: {
        orgId,
        eventId,
        source: set.source,
        ingestionRequestId: set.ingestionRequestId,
        fanbase: (set.fanbase ?? undefined) as Prisma.InputJsonValue | undefined,
        active: true,
        personas: {
          create: cards.map((c) => ({
            orgId,
            key: c.key,
            name: c.name,
            card: c as unknown as Prisma.InputJsonValue,
            weight: c.weight,
          })),
        },
      },
    });
  }
}

function toPersona(row: {
  id: string;
  key: string;
  name: string;
  card: unknown;
  weight: number;
  enabled: boolean;
}): Persona[] {
  const clamp = (w: number) => Math.min(1, Math.max(0, w));
  const stored = row.card as { weight?: unknown };
  const card = PersonaCardSchema.safeParse({
    ...(row.card as object),
    key: row.key,
    name: row.name,
    weight: clamp(row.weight),
  });
  if (!card.success) return [];
  // The card keeps the weight ingestion gave it: that is the share of the fan base.
  const fanShare = clamp(typeof stored.weight === 'number' ? stored.weight : row.weight);
  return [{ ...card.data, id: row.id, enabled: row.enabled, fanShare }];
}
