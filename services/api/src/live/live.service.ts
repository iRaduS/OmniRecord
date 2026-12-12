import { Injectable } from '@nestjs/common';
import { EventEmitter } from 'node:events';
import { parseEventCorrelation } from '../jobs/lifecycle';

/** What changed for an event; the dashboard refetches the matching queries. */
export type LiveTopic = 'clips' | 'event' | 'jobs' | 'personas' | 'links' | 'renders';
export type LiveListener = (topics: LiveTopic[]) => void;

export const liveKey = (orgId: string, eventId: string) => `${orgId}:${eventId}`;

/**
 * Pushes "this event changed" to dashboards watching it (`GET …/events/:eventId/live`, server-sent
 * events). In-process: one API instance is the POC setup. With several instances this would fan
 * out over the RabbitMQ events exchange instead. Messages carry topics only, never data: the
 * dashboard refetches through the normal, org-guarded endpoints.
 */
@Injectable()
export class LiveService {
  private readonly bus = new EventEmitter();

  constructor() {
    // Each open dashboard tab is one listener; don't warn at the default of 10.
    this.bus.setMaxListeners(0);
  }

  subscribe(orgId: string, eventId: string, listener: LiveListener): () => void {
    const key = liveKey(orgId, eventId);
    this.bus.on(key, listener);
    return () => this.bus.off(key, listener);
  }

  emit(orgId: string, eventId: string, topics: LiveTopic[]): void {
    this.bus.emit(liveKey(orgId, eventId), topics);
  }

  /** For job changes: jobs carry their event in the correlation id (`event:<id>`). */
  emitForJob(job: { orgId: string | null; correlationId: string }): void {
    const eventId = parseEventCorrelation(job.correlationId);
    if (job.orgId && eventId) this.emit(job.orgId, eventId, ['jobs']);
  }

  listeners(orgId: string, eventId: string): number {
    return this.bus.listenerCount(liveKey(orgId, eventId));
  }
}
