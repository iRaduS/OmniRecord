/**
 * FEO maths against numbers worked out by hand (the working is in the comments).
 * Fixture: 2 personas (w = 0.6, 0.4), 3 candidates of 100 s, default weights.
 * Every criterion of a verdict has the same value, so taste equals that value.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CRITERIA, DEFAULT_SWARM_CONFIG, type Verdict } from '@omnirecord/contracts';
import { aggregateRender, type AggregateEvaluation } from '../src/aggregate/aggregate';
import {
  absoluteAppeal,
  compareForRank,
  disagreement,
  feoScore,
  halfLife,
  hookRetention,
  personaScore,
  readPersona,
  relativeIndex,
  retentionCurve,
  taste,
  watchPercent,
} from '../src/aggregate/scoring';

const close = (actual: number | null | undefined, expected: number, eps = 1e-3) =>
  assert.ok(
    actual != null && Math.abs(actual - expected) < eps,
    `expected ${expected}, got ${actual}`,
  );

function verdict(all: number, watchedUntilS: number, wouldShare: number): Verdict {
  return {
    firstImpression: 'x',
    moments: [],
    watchedUntilS,
    scrollReason: 'none',
    favoriteShot: 1,
    leastFavoriteShot: 1,
    criteria: Object.fromEntries(CRITERIA.map((c) => [c, all])) as Verdict['criteria'],
    wouldShare,
    wouldComment: 0,
    comment: `c${all}`,
    why: 'w',
    overall: all,
  };
}

const done = (
  candidateId: string,
  personaKey: string,
  v: Verdict,
  repeat = 0,
): AggregateEvaluation => ({
  candidateId,
  personaKey,
  repeat,
  status: 'done',
  verdict: v,
  anomaly: false,
  error: null,
});

const personas = [
  { key: 'p1', weight: 0.6 },
  { key: 'p2', weight: 0.4 },
];
const candidates = [
  { id: 'X', index: 0, durationS: 100, craft: 80 },
  { id: 'Y', index: 1, durationS: 100, craft: 60 },
  { id: 'Z', index: 2, durationS: 100, craft: 70 },
];
// ps = 0.5·taste + 0.3·watch + 0.2·share
// X: p1 0.5·80 + 0.3·100 + 0.2·70 = 84    p2 0.5·60 + 0.3·50 + 0.2·40 = 53
// Y: p1 0.5·70 + 0.3·100 + 0.2·60 = 77    p2 = 77
// Z: p1 0.5·50 + 0.3·20 + 0.2·20 = 35     p2 0.5·90 + 0.3·100 + 0.2·90 = 93
const evaluations: AggregateEvaluation[] = [
  done('X', 'p1', verdict(80, 100, 70)),
  done('X', 'p2', verdict(60, 50, 40)),
  done('Y', 'p1', verdict(70, 100, 60)),
  done('Y', 'p2', verdict(70, 100, 60)),
  done('Z', 'p1', verdict(50, 20, 20)),
  done('Z', 'p2', verdict(90, 100, 90)),
];
const config = {
  criteriaWeights: DEFAULT_SWARM_CONFIG.criteriaWeights,
  feoWeights: DEFAULT_SWARM_CONFIG.feoWeights,
  topK: 2,
};

describe('persona score', () => {
  it('weights taste, watch and share 0.5 / 0.3 / 0.2', () => {
    close(personaScore({ taste: 80, watch: 100, share: 70 }), 84);
    close(personaScore({ taste: 60, watch: 50, share: 40 }), 53);
  });

  it('computes taste with the criteria weights', () => {
    // hook 100 at 0.2, everything else 50 at 0.8 → 20 + 40 = 60
    const criteria = { ...verdict(50, 0, 0).criteria, hook: 100 };
    close(taste(criteria, DEFAULT_SWARM_CONFIG.criteriaWeights), 60);
  });

  it('clamps watch to 0–100', () => {
    close(watchPercent(50, 200), 25);
    close(watchPercent(250, 200), 100);
  });

  it('averages repeats', () => {
    // repeats score 84 and 53 → 68.5; watch (100 + 50) / 2 = 75
    const r = readPersona(
      [verdict(80, 100, 70), verdict(60, 50, 40)],
      100,
      DEFAULT_SWARM_CONFIG.criteriaWeights,
    );
    close(r?.ps, 68.5);
    close(r?.watch, 75);
    assert.deepEqual(r?.watchedUntilS, [100, 50]);
  });
});

describe('absolute appeal and disagreement', () => {
  it('A = Σ w·ps', () => {
    // X: 0.6·84 + 0.4·53 = 50.4 + 21.2 = 71.6
    close(
      absoluteAppeal([
        { weight: 0.6, ps: 84 },
        { weight: 0.4, ps: 53 },
      ]),
      71.6,
    );
  });

  it('disagreement is the weighted population std', () => {
    // Z: mean 58.2; 0.6·(−23.2)² + 0.4·34.8² = 322.944 + 484.416 = 807.36; √ = 28.4141
    close(
      disagreement([
        { weight: 0.6, ps: 35 },
        { weight: 0.4, ps: 93 },
      ]),
      28.4141,
    );
  });
});

describe('relative index', () => {
  const cells = [
    { candidateId: 'X', personaKey: 'p1', ps: 84 },
    { candidateId: 'Y', personaKey: 'p1', ps: 77 },
    { candidateId: 'Z', personaKey: 'p1', ps: 35 },
    { candidateId: 'X', personaKey: 'p2', ps: 53 },
    { candidateId: 'Y', personaKey: 'p2', ps: 77 },
    { candidateId: 'Z', personaKey: 'p2', ps: 93 },
  ];
  const weights = { p1: 0.6, p2: 0.4 };

  it('standardizes each persona across candidates', () => {
    // p1: mean 65.3333, std √468.2222 = 21.63844 → z X 0.862662, Y 0.539158, Z −1.401820
    // p2: mean 74.3333, std √270.2222 = 16.43844 → z X −1.297771, Y 0.162221, Z 1.135550
    // R(X) = 50 + 20·(0.6·0.862662 − 0.4·1.297771) = 50 + 20·(−0.001511) = 49.9698
    // R(Y) = 50 + 20·(0.323495 + 0.064888) = 57.7677
    // R(Z) = 50 + 20·(−0.841092 + 0.454220) = 42.2626
    const r = relativeIndex(cells, weights, { X: 71.6, Y: 77, Z: 58.2 });
    close(r.X, 49.9698);
    close(r.Y, 57.7677);
    close(r.Z, 42.2626);
  });

  it('equals A with a single candidate', () => {
    const r = relativeIndex(cells.slice(0, 1), weights, { X: 84 });
    assert.equal(r.X, 84);
  });

  it('treats a std under one point as one point', () => {
    // p1 rates 70 and 70.5: std 0.25 → scale 1, z = ∓0.25 → R = 50 ∓ 5
    const r = relativeIndex(
      [
        { candidateId: 'A', personaKey: 'p1', ps: 70 },
        { candidateId: 'B', personaKey: 'p1', ps: 70.5 },
      ],
      { p1: 1 },
      { A: 70, B: 70.5 },
    );
    close(r.A, 45);
    close(r.B, 55);
  });

  it('clamps to 0–100', () => {
    // 10 candidates, one at 0 and nine at 100: mean 90, std √((90² + 9·10²) / 10) = 30
    // z = −3 → 50 − 60 = −10 → 0; the others z = 1/3 → 56.67
    const ids = 'ABCDEFGHIJ'.split('');
    const cells = ids.map((id, i) => ({ candidateId: id, personaKey: 'p', ps: i === 0 ? 0 : 100 }));
    const r = relativeIndex(cells, { p: 1 }, Object.fromEntries(ids.map((id) => [id, 50])));
    assert.equal(r.A, 0);
    close(r.B, 56.6667);
  });
});

describe('FEO', () => {
  it('combines 0.5·A + 0.3·R + 0.2·C and rounds', () => {
    // X: 35.8 + 14.9909 + 16 = 66.79 → 67
    assert.equal(
      feoScore({ absolute: 71.6, relative: 49.9698, craft: 80 }, DEFAULT_SWARM_CONFIG.feoWeights),
      67,
    );
  });

  it('renormalizes without a craft score', () => {
    // (0.5·71.6 + 0.3·49.9698) / 0.8 = 50.7909 / 0.8 = 63.49 → 63
    assert.equal(
      feoScore({ absolute: 71.6, relative: 49.9698, craft: null }, DEFAULT_SWARM_CONFIG.feoWeights),
      63,
    );
  });
});

describe('retention', () => {
  // weights 0.5 / 0.3 / 0.2; watched [2], [10, 4] (two repeats), [100]; D = 10.4 → t = 0…10
  const watches = [
    { weight: 0.5, watchedUntilS: [2] },
    { weight: 0.3, watchedUntilS: [10, 4] },
    { weight: 0.2, watchedUntilS: [100] },
  ];
  const curve = retentionCurve(watches, 10.4);

  it('is the weighted share still watching at each second', () => {
    // t ≤ 2: 1; t = 3, 4: 0.3 + 0.2 = 0.5; t = 5…10: 0.3·½ + 0.2 = 0.35
    assert.deepEqual(curve, [1, 1, 1, 0.5, 0.5, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35]);
  });

  it('reads hook retention at 3 s and the half-life', () => {
    assert.equal(hookRetention(curve), 0.5);
    assert.equal(halfLife(curve), 5);
    assert.equal(halfLife([1, 0.9, 0.5]), null);
  });

  it('keeps a full watch at 1 on the last sample', () => {
    assert.deepEqual(retentionCurve([{ weight: 1, watchedUntilS: [180.6] }], 180.6).at(-1), 1);
  });

  it('ignores personas without a valid verdict', () => {
    const c = retentionCurve(
      [
        { weight: 0.5, watchedUntilS: [] },
        { weight: 0.5, watchedUntilS: [1] },
      ],
      3,
    );
    assert.deepEqual(c, [1, 1, 0, 0]);
  });
});

describe('ranking', () => {
  const item = (id: string, index: number, feo: number | null, hook = 0.5, dis = 10) => ({
    id,
    index,
    feo,
    hookRetention: hook,
    disagreement: dis,
  });

  it('sorts by FEO, then hook retention, then lower disagreement, then index', () => {
    const items = [
      item('e', 4, null),
      item('d', 3, 70, 0.8, 12),
      item('c', 2, 70, 0.8, 9),
      item('b', 1, 70, 0.9, 30),
      item('a', 0, 75),
      item('f', 5, 70, 0.8, 9),
    ];
    assert.deepEqual(
      [...items].sort(compareForRank).map((i) => i.id),
      ['a', 'b', 'c', 'f', 'd', 'e'],
    );
  });

  it('ignores float noise below the displayed precision', () => {
    const a = item('a', 1, 70, 0.50001, 10);
    const b = item('b', 0, 70, 0.5, 10.04);
    assert.deepEqual(
      [a, b].sort(compareForRank).map((i) => i.id),
      ['b', 'a'],
    );
  });
});

describe('aggregateRender', () => {
  const result = aggregateRender({ candidates, personas, evaluations, config });
  const byId = Object.fromEntries(result.scores.map((s) => [s.candidateId, s]));

  it('computes A, R, C and FEO per candidate', () => {
    // Y: 0.5·77 + 0.3·57.7677 + 0.2·60 = 38.5 + 17.3303 + 12 = 67.83 → 68
    // Z: 0.5·58.2 + 0.3·42.2626 + 0.2·70 = 29.1 + 12.6788 + 14 = 55.78 → 56
    assert.equal(byId.X?.feo, 67);
    assert.equal(byId.Y?.feo, 68);
    assert.equal(byId.Z?.feo, 56);
    assert.equal(byId.X?.absolute, 71.6);
    assert.equal(byId.Y?.relative, 57.8);
    assert.equal(byId.Z?.craft, 70);
  });

  it('ranks and marks the top K', () => {
    assert.deepEqual(
      result.scores.map((s) => [s.candidateId, s.rank]),
      [
        ['Y', 1],
        ['X', 2],
        ['Z', 3],
      ],
    );
    assert.deepEqual(result.topK, ['Y', 'X']);
  });

  it('fills the per-candidate outputs', () => {
    const x = byId.X!;
    // criteria: 0.6·80 + 0.4·60 = 72 each; share intent: 0.6·70 + 0.4·40 = 58
    assert.equal(x.criteria?.hook, 72);
    assert.equal(x.shareIntent, 58);
    // p2 leaves at 50 s: retention 1 up to 50 s, then 0.6
    assert.equal(x.retention.length, 101);
    assert.equal(x.retention[50], 1);
    assert.equal(x.retention[51], 0.6);
    assert.equal(x.hookRetention, 1);
    assert.equal(x.halfLifeS, null);
    // disagreement: 0.6·12.4² + 0.4·18.6² = 230.64 → 15.2; Z is 28.4 → polarizing
    assert.equal(x.disagreement, 15.2);
    assert.equal(x.polarizing, false);
    assert.equal(byId.Z?.polarizing, true);
    assert.deepEqual(
      x.topComments.map((c) => c.personaKey),
      ['p1', 'p2'],
    );
    assert.deepEqual(x.byPersona[1], {
      personaKey: 'p2',
      status: 'done',
      anomaly: false,
      error: null,
      personaScore: 53,
      taste: 60,
      watch: 50,
      share: 40,
      watchedUntilS: [50],
      comment: 'c60',
      why: 'w',
      criteria: verdict(60, 0, 0).criteria,
    });
    assert.deepEqual(result.verdicts, { total: 6, done: 6, failed: 0 });
  });

  it('renormalizes over the personas that answered', () => {
    // p2 fails on X: A(X) = ps(p1) = 84; the failure is reported, not hidden
    const failed: AggregateEvaluation = {
      candidateId: 'X',
      personaKey: 'p2',
      repeat: 0,
      status: 'failed',
      verdict: null,
      anomaly: false,
      error: 'invalid output after one repair',
    };
    const r = aggregateRender({
      candidates,
      personas,
      evaluations: [evaluations[0]!, failed, ...evaluations.slice(2)],
      config,
    });
    const x = r.scores.find((s) => s.candidateId === 'X')!;
    assert.equal(x.absolute, 84);
    assert.equal(x.byPersona[1]?.status, 'failed');
    assert.equal(x.byPersona[1]?.error, 'invalid output after one repair');
    assert.equal(x.disagreement, 0);
    assert.deepEqual(r.verdicts, { total: 6, done: 5, failed: 1 });
  });

  it('ranks a candidate without any verdict last with a null FEO', () => {
    const r = aggregateRender({
      candidates,
      personas,
      evaluations: evaluations.filter((e) => e.candidateId !== 'Y'),
      config,
    });
    const last = r.scores.at(-1)!;
    assert.equal(last.candidateId, 'Y');
    assert.equal(last.feo, null);
    assert.deepEqual(last.retention, []);
    assert.equal(last.byPersona[0]?.status, 'queued');
    assert.ok(!r.topK.includes('Y'));
  });

  it('is independent of input order', () => {
    const shuffled = aggregateRender({
      candidates: [...candidates].reverse(),
      personas: [...personas].reverse(),
      evaluations: [...evaluations].reverse(),
      config,
    });
    assert.deepEqual(
      shuffled.scores.map((s) => [s.candidateId, s.feo]),
      result.scores.map((s) => [s.candidateId, s.feo]),
    );
  });
});
