import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  MARK_PATH,
  discPieces,
  dropEvents,
  halfLife,
  hashKey,
  radarGeometry,
  retentionFromWatches,
  sigilCut,
} from './geometry.ts';

// Expected strings come from design/reference/encore_geometry.py.
test('mark path matches the Python reference', () => {
  assert.equal(
    MARK_PATH,
    'M48.15 99.97L83.38 12.77A50 50 0 1 0 48.15 99.97ZM53.58 99.87L87.22 16.61A50 50 0 0 1 53.58 99.87Z',
  );
  assert.equal(
    discPieces(25, -0.35, 0.16),
    'M81.83 88.56L0 50.41A50 50 0 0 0 81.83 88.56ZM87.93 82.58L0.66 41.89A50 50 0 1 1 87.93 82.58Z',
  );
});

test('sigil cuts: canvas personas keep their cut, others hash away from the logo angle', () => {
  assert.deepEqual(sigilCut('casual-scroller'), { angle: 90, offset: 0.45 });
  for (const key of [
    'night-owl',
    'tiktok-dancer',
    'vinyl-collector',
    'x',
    'a-b-c',
    'festival-family',
  ]) {
    const { angle, offset } = sigilCut(key);
    assert.ok(angle >= 0 && angle < 180);
    assert.ok(Math.abs(angle - 112) >= 12, `${key} angle ${angle} too close to the logo cut`);
    assert.ok(offset >= -0.45 && offset <= 0.45);
    assert.deepEqual(sigilCut(key), { angle, offset }, 'stable');
  }
  assert.notEqual(hashKey('a'), hashKey('b'));
});

test('retention follows docs/SWARM.md §6 and finds the drops', () => {
  const watches = [
    { key: 'a', weight: 0.5, watchedUntilS: [10] },
    { key: 'b', weight: 0.5, watchedUntilS: [4, 10] },
  ];
  const r = retentionFromWatches(watches, 10);
  assert.equal(r.length, 11);
  assert.equal(r[0], 1);
  assert.equal(r[5], 0.75);
  assert.equal(r[10], 1 - 0.25);
  assert.deepEqual(dropEvents(watches, 10), [{ key: 'b', t: 4 }]);
  assert.equal(halfLife([1, 0.8, 0.4]), 2);
  assert.equal(halfLife([1, 0.8]), null);
});

test('radar has eight axes clockwise from the top', () => {
  const v = {
    hook: 100,
    energy: 50,
    emotion: 50,
    artist: 50,
    crowd: 50,
    sound: 50,
    visual: 50,
    shareable: 50,
  };
  const g = radarGeometry(v, 200);
  assert.equal(g.points.length, 8);
  assert.equal(g.points[0]!.key, 'hook');
  assert.ok(Math.abs(g.points[0]!.x - 100) < 1e-9);
  assert.ok(g.points[0]!.y < 100);
  assert.equal(g.rings.length, 4);
});
