import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { eventCorrelation, parseEventCorrelation } from '../src/jobs/lifecycle';
import { LiveService, type LiveTopic } from '../src/live/live.service';

describe('live updates', () => {
  it('delivers changes only to listeners of that org and event', () => {
    const live = new LiveService();
    const got: LiveTopic[][] = [];
    const other: LiveTopic[][] = [];
    const off = live.subscribe('org-a', 'ev-1', (t) => got.push(t));
    live.subscribe('org-a', 'ev-2', (t) => other.push(t));
    live.subscribe('org-b', 'ev-1', (t) => other.push(t));
    live.emit('org-a', 'ev-1', ['clips', 'event']);
    assert.deepEqual(got, [['clips', 'event']]);
    assert.deepEqual(other, []);
    off();
    live.emit('org-a', 'ev-1', ['clips']);
    assert.equal(got.length, 1, 'unsubscribed listeners hear nothing');
    assert.equal(live.listeners('org-a', 'ev-1'), 0);
  });

  it('routes job changes to their event through the correlation id', () => {
    const live = new LiveService();
    const got: LiveTopic[][] = [];
    live.subscribe('org-a', 'ev-1', (t) => got.push(t));
    live.emitForJob({ orgId: 'org-a', correlationId: eventCorrelation('ev-1') });
    live.emitForJob({ orgId: null, correlationId: eventCorrelation('ev-1') });
    live.emitForJob({ orgId: 'org-a', correlationId: 'render:xyz' });
    assert.deepEqual(got, [['jobs']]);
  });

  it('reads the event id out of a correlation id', () => {
    assert.equal(parseEventCorrelation(eventCorrelation('abc')), 'abc');
    assert.equal(parseEventCorrelation('event:'), null);
    assert.equal(parseEventCorrelation('something-else'), null);
  });
});
