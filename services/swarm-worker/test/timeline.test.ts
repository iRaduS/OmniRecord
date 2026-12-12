import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CandidateDossierSchema } from '@omnirecord/contracts';
import {
  boundsLine,
  clock,
  cutOnBeat,
  energyBlock,
  parseBoundsLine,
  renderTimeline,
} from '../src/perception/timeline';
import { cleanLine, scrubPii } from '../src/privacy';
import { loadAnalysisFixture } from './fixtures/load';

describe('analysis fixture', () => {
  it('matches the dossier and perception contracts', () => {
    const analysis = loadAnalysisFixture();
    assert.equal(analysis.dossier.shots.length, 6);
  });

  it('rejects shots out of order', () => {
    const { dossier } = loadAnalysisFixture();
    const swapped = { ...dossier, shots: [dossier.shots[1]!, dossier.shots[0]!] };
    assert.equal(CandidateDossierSchema.safeParse(swapped).success, false);
  });
});

describe('timeline renderer', () => {
  it('renders the documented format', () => {
    // Worked by hand from the fixture: music blocks are the mean of the half-second windows
    // inside each shot (shot 1: 0.22…0.33 → 0.276 → ▃), cuts within 0.1 s of a beat are on it.
    const expected = [
      'VIDEO A (0:15, 6 shots from 5 fan clips; 1 generated transition)',
      'Format: Vertical video, fan-filmed concert clips edited together over the song.',
      'Music energy per 10s: ▅▆   tempo ~124 BPM',
      'Big energy rises at: 0:07   Cuts on the beat: 80%',
      'Sound: -9.8 LUFS, clipping on 0.1% of samples',
      '',
      '[0:00-0:02] SHOT 1 (2.4s; sharp, steady; music ▃)',
      '   Stage lights come on as the artist walks out',
      '   view: front of the floor, centre; shows: performer, crowd; moment: intro; visual energy 7/10',
      '',
      '[0:02-0:04] SHOT 2 (1.9s; shaky, dark; cut on the beat; music ▄)',
      '   Phones held up in the dark crowd, the stage far away',
      '   view: middle of the crowd; shows: crowd; moment: verse; visual energy 4/10; obstruction: phone screens in the lower third; on-screen text: "[handle]"',
      '',
      '[0:04-0:08] SHOT 3 (3.4s; sharp, well-lit; cut on the beat; music ▅)',
      '   The artist sings the chorus at the edge of the stage',
      '   view: front row, left; shows: performer; moment: chorus; visual energy 8/10',
      '',
      '[0:07-0:09] SHOT 4 (1.0s; generated transition; cut on the beat; music ▇)',
      '   A light sweep bridges two angles of the stage',
      '   view: generated; shows: no performer or crowd; moment: build; visual energy 6/10',
      '',
      '[0:08-0:12] SHOT 5 (3.6s; blown-out; cut on the beat; music █)',
      '   The drop hits and the whole floor jumps under white strobes',
      '   view: back of the floor, high; shows: performer, crowd; moment: drop; visual energy 10/10',
      '',
      '[0:12-0:15] SHOT 6 (3.1s; soft; music ▆)',
    ].join('\n');
    assert.equal(renderTimeline(loadAnalysisFixture()), expected);
  });

  it('never shows clip ids', () => {
    const analysis = loadAnalysisFixture();
    const text = renderTimeline(analysis);
    for (const shot of analysis.dossier.shots) {
      if (shot.clipId) assert.ok(!text.includes(shot.clipId));
    }
  });

  it('renders without perception', () => {
    const { dossier } = loadAnalysisFixture();
    const text = renderTimeline({ dossier }, { label: 'C' });
    assert.ok(text.startsWith('VIDEO C (0:15'));
    assert.ok(!text.includes('view:'));
  });

  it('formats helpers', () => {
    assert.equal(clock(181.2), '3:01');
    assert.equal(clock(59.9), '0:59');
    assert.equal(energyBlock(0), '▁');
    assert.equal(energyBlock(1), '█');
    assert.equal(cutOnBeat(7.8, [7.74]), true);
    assert.equal(cutOnBeat(12.3, [12.1, 12.58]), false);
  });

  it('round-trips the bounds line', () => {
    assert.deepEqual(parseBoundsLine(boundsLine(181.24, 74)), { durationS: 181.2, shotCount: 74 });
  });
});

describe('PII scrubbing', () => {
  it('removes handles, emails, links and phone numbers', () => {
    assert.equal(
      scrubPii('by @ana.pop, mail ana@example.com, https://tiktok.com/x or +40 721 234 567'),
      'by [handle], mail [email], [link] or [number]',
    );
  });

  it('keeps times and scores', () => {
    assert.equal(
      scrubPii('at 1:52 the crowd, 8/10, -9.8 LUFS'),
      'at 1:52 the crowd, 8/10, -9.8 LUFS',
    );
  });

  it('collapses and caps a line', () => {
    assert.equal(cleanLine('a\n  b', 10), 'a b');
    assert.equal(cleanLine('x'.repeat(20), 10), `${'x'.repeat(9)}…`);
  });
});
