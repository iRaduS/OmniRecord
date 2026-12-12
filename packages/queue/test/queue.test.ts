import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { JOB_TYPES } from '@omnirecord/contracts';
import {
  EXCHANGES,
  ORCHESTRATOR_QUEUE,
  RETRY_DELAYS_MS,
  decideRetry,
  deadQueue,
  jobQueue,
  topologyDeclarations,
} from '../src';

describe('decideRetry', () => {
  it('backs off through the delays, repeating the last one', () => {
    const delays = [1, 2, 3, 4].map((attempt) => {
      const d = decideRetry('swarm.evaluate', attempt, { maxAttempts: 5 });
      assert.equal(d.kind, 'retry');
      return d.kind === 'retry' ? d.delayMs : -1;
    });
    assert.deepEqual(delays, [10_000, 60_000, 300_000, 300_000]);
  });

  it('dead-letters at maxAttempts', () => {
    const d = decideRetry('swarm.evaluate', 5, { maxAttempts: 5 });
    assert.deepEqual(d, { kind: 'dead', exchange: EXCHANGES.dlx, routingKey: 'swarm.evaluate' });
  });

  it('dead-letters non-retryable failures immediately', () => {
    assert.equal(decideRetry('media.probe', 1, { retryable: false }).kind, 'dead');
  });

  it('increments the attempt for retries', () => {
    const d = decideRetry('media.probe', 2);
    assert.equal(d.kind === 'retry' && d.nextAttempt, 3);
  });
});

describe('topology', () => {
  const decls = topologyDeclarations();

  it('declares a job queue, retry queues and a dead-letter queue per job type', () => {
    for (const type of JOB_TYPES) {
      assert.ok(decls.some((d) => d.queue === jobQueue(type) && d.routingKey === type));
      assert.ok(decls.some((d) => d.queue === deadQueue(type) && d.exchange === EXCHANGES.dlx));
      const retries = decls.filter(
        (d) => d.exchange === EXCHANGES.retry && d.queue.startsWith(`retry.${type}.`),
      );
      assert.equal(retries.length, RETRY_DELAYS_MS.length);
    }
  });

  it('retry queues dead-letter back into the jobs exchange with the job type', () => {
    const retry = decls.find((d) => d.queue === 'retry.media.probe.10s');
    assert.deepEqual(retry?.arguments, {
      'x-message-ttl': 10_000,
      'x-dead-letter-exchange': EXCHANGES.jobs,
      'x-dead-letter-routing-key': 'media.probe',
    });
  });

  it('routes job and analyzer result signals to the orchestrator', () => {
    const keys = decls.filter((d) => d.queue === ORCHESTRATOR_QUEUE).map((d) => d.routingKey);
    assert.deepEqual(keys.sort(), ['job.#', 'results.#']);
  });
});
