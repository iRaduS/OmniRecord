import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { eventCorrelation, parseEventCorrelation } from '../src/jobs/lifecycle';
import { LiveService, type OrgChange } from '../src/live/live.service';

describe('live updates', () => {
  it("delivers an org's changes only to that org, with the events list alongside", () => {
    const live = new LiveService();
    const got: OrgChange[] = [];
    const other: OrgChange[] = [];
    const off = live.subscribeOrg('org-a', (c) => got.push(c));
    live.subscribeOrg('org-b', (c) => other.push(c));
    live.emit('org-a', 'ev-1', ['clips'], { kind: 'clips_received', count: 2 });
    live.emitOrg('org-a', ['members'], { kind: 'member_joined', name: 'Jany' });
    assert.deepEqual(got, [
      {
        eventId: 'ev-1',
        topics: ['clips', 'events'],
        notice: { kind: 'clips_received', count: 2 },
      },
      { topics: ['members'], notice: { kind: 'member_joined', name: 'Jany' } },
    ]);
    assert.deepEqual(other, []);
    off();
    live.emit('org-a', 'ev-1', ['clips']);
    assert.equal(got.length, 2, 'unsubscribed listeners hear nothing');
    assert.equal(live.listeners('org-a'), 0);
  });

  it("tells a fan's page only about its own submission", () => {
    const live = new LiveService();
    let mine = 0;
    let theirs = 0;
    live.subscribeSubmission('sub-1', () => mine++);
    live.subscribeSubmission('sub-2', () => theirs++);
    live.emitSubmission('sub-1');
    assert.equal(mine, 1);
    assert.equal(theirs, 0);
  });

  it('routes job changes to their event through the correlation id', () => {
    const live = new LiveService();
    const got: OrgChange[] = [];
    live.subscribeOrg('org-a', (c) => got.push(c));
    live.emitForJob({ orgId: 'org-a', correlationId: eventCorrelation('ev-1') });
    live.emitForJob({ orgId: null, correlationId: eventCorrelation('ev-1') });
    live.emitForJob({ orgId: 'org-a', correlationId: 'render:xyz' });
    assert.deepEqual(got, [{ eventId: 'ev-1', topics: ['jobs', 'events'] }]);
  });

  it('reads the event id out of a correlation id', () => {
    assert.equal(parseEventCorrelation(eventCorrelation('abc')), 'abc');
    assert.equal(parseEventCorrelation('event:'), null);
    assert.equal(parseEventCorrelation('something-else'), null);
  });
});
