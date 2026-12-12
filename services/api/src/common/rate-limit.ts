import { Injectable, type OnModuleDestroy } from '@nestjs/common';
import { rateLimited } from './errors';

export interface RateRule {
  /** Max hits inside the window. */
  limit: number;
  windowMs: number;
}

export type RateDecision = { allowed: true } | { allowed: false; retryAfterMs: number };

/**
 * Sliding-window log per key. Pure apart from the map it owns; the clock is passed in, so it is
 * tested without timers. In memory: one API process is the POC deployment (docs/INFRA.md).
 */
export class SlidingWindowLimiter {
  private readonly hits = new Map<string, number[]>();

  hit(key: string, rule: RateRule, now: number): RateDecision {
    const since = now - rule.windowMs;
    const log = (this.hits.get(key) ?? []).filter((t) => t > since);
    if (log.length >= rule.limit) {
      this.hits.set(key, log);
      return { allowed: false, retryAfterMs: Math.max(1, log[0]! + rule.windowMs - now) };
    }
    log.push(now);
    this.hits.set(key, log);
    return { allowed: true };
  }

  /** Drops keys with no hit inside `maxWindowMs`, so the map doesn't grow forever. */
  prune(now: number, maxWindowMs: number): void {
    for (const [key, log] of this.hits) {
      if (!log.length || log[log.length - 1]! <= now - maxWindowMs) this.hits.delete(key);
    }
  }

  get size(): number {
    return this.hits.size;
  }
}

/** Named limits used by the controllers. Keys never contain raw IPs or emails (hashed by callers). */
export const RATE_RULES = {
  loginPerIp: { limit: 30, windowMs: 10 * 60_000 },
  loginPerAccount: { limit: 10, windowMs: 10 * 60_000 },
  signupPerIp: { limit: 10, windowMs: 60 * 60_000 },
  refreshPerIp: { limit: 120, windowMs: 60_000 },
  invitePerIp: { limit: 60, windowMs: 10 * 60_000 },
  linkCardPerIp: { limit: 60, windowMs: 60_000 },
  submissionPerIp: { limit: 12, windowMs: 10 * 60_000 },
  submissionPerLink: { limit: 600, windowMs: 10 * 60_000 },
  submissionCallsPerIp: { limit: 300, windowMs: 10 * 60_000 },
} satisfies Record<string, RateRule>;

@Injectable()
export class RateLimitService implements OnModuleDestroy {
  private readonly limiter = new SlidingWindowLimiter();
  private readonly timer = setInterval(
    () => this.limiter.prune(Date.now(), 60 * 60_000),
    5 * 60_000,
  ).unref();

  /** Throws 429 (with Retry-After) when the key is over its rule. */
  consume(key: string, rule: RateRule): void {
    const d = this.limiter.hit(key, rule, Date.now());
    if (!d.allowed) throw rateLimited(Math.ceil(d.retryAfterMs / 1000));
  }

  onModuleDestroy(): void {
    clearInterval(this.timer);
  }
}
