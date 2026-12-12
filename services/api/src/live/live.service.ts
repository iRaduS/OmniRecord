import { Injectable } from '@nestjs/common';
import { EventEmitter } from 'node:events';
import { parseEventCorrelation } from '../jobs/lifecycle';

/** What changed inside one event; the dashboard refetches the matching queries. */
export type EventTopic = 'clips' | 'event' | 'jobs' | 'personas' | 'links' | 'renders';
/** What changed at the org level. `events` (the list) rides along with every event change. */
export type OrgTopic = 'events' | 'members';
export type LiveTopic = EventTopic | OrgTopic;

/** Something worth a toast. Never fan PII: counts and staff names only. */
export type LiveNotice =
  | { kind: 'clips_received'; count: number }
  | { kind: 'personas_ready' }
  | { kind: 'member_joined'; name: string };

export interface OrgChange {
  eventId?: string;
  topics: LiveTopic[];
  notice?: LiveNotice;
}

const orgKey = (orgId: string) => `org:${orgId}`;
const submissionKey = (id: string) => `submission:${id}`;

/**
 * Pushes "this changed" to whoever is watching, over server-sent events:
 * - `GET /orgs/:orgId/live`: one stream per dashboard tab, for everything in that org.
 * - `GET /public/submissions/:id/live`: the fan's page, for their own clips.
 * In-process: one API instance is the POC setup; several instances would fan out over the
 * RabbitMQ events exchange instead. Messages name what changed; clients refetch through the
 * normal guarded endpoints, so no data, and no fan PII, travels on a stream.
 */
@Injectable()
export class LiveService {
  private readonly bus = new EventEmitter();

  constructor() {
    // Each open tab or fan page is one listener; don't warn at the default of 10.
    this.bus.setMaxListeners(0);
  }

  subscribeOrg(orgId: string, listener: (change: OrgChange) => void): () => void {
    return this.on(orgKey(orgId), listener);
  }

  subscribeSubmission(submissionId: string, listener: () => void): () => void {
    return this.on(submissionKey(submissionId), listener);
  }

  /** Something inside an event changed; the org's events list is refreshed too. */
  emit(orgId: string, eventId: string, topics: EventTopic[], notice?: LiveNotice): void {
    const change: OrgChange = { eventId, topics: [...topics, 'events'] };
    if (notice) change.notice = notice;
    this.bus.emit(orgKey(orgId), change);
  }

  /** An org-level change (members, invites). */
  emitOrg(orgId: string, topics: OrgTopic[], notice?: LiveNotice): void {
    const change: OrgChange = { topics };
    if (notice) change.notice = notice;
    this.bus.emit(orgKey(orgId), change);
  }

  emitSubmission(submissionId: string): void {
    this.bus.emit(submissionKey(submissionId));
  }

  /** For job changes: jobs carry their event in the correlation id (`event:<id>`). */
  emitForJob(job: { orgId: string | null; correlationId: string }): void {
    const eventId = parseEventCorrelation(job.correlationId);
    if (job.orgId && eventId) this.emit(job.orgId, eventId, ['jobs']);
  }

  listeners(orgId: string): number {
    return this.bus.listenerCount(orgKey(orgId));
  }

  private on<T extends unknown[]>(key: string, listener: (...args: T) => void): () => void {
    this.bus.on(key, listener as (...args: unknown[]) => void);
    return () => this.bus.off(key, listener as (...args: unknown[]) => void);
  }
}
