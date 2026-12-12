import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  personaToggleChanges,
  personaWeightChanges,
  spreadPercents,
  type PersonaChange,
  type WeightedPersona,
} from './weights.ts';

const personas = (...rows: [string, number, boolean?][]): WeightedPersona[] =>
  rows.map(([id, weight, enabled = true]) => ({ id, weight, enabled }));

/** The weights after applying the changes, in whole percents. */
function after(list: WeightedPersona[], changes: PersonaChange[]) {
  return Object.fromEntries(
    list.map((p) => {
      const c = changes.find((x) => x.personaId === p.id);
      return [p.id, Math.round((c?.weight ?? p.weight) * 100)];
    }),
  );
}

const enabledTotal = (list: WeightedPersona[], changes: PersonaChange[]) => {
  const w = after(list, changes);
  return list
    .filter((p) => changes.find((c) => c.personaId === p.id)?.enabled ?? p.enabled)
    .reduce((s, p) => s + (w[p.id] ?? 0), 0);
};

test('spreadPercents splits in proportion and adds up exactly', () => {
  assert.deepEqual(spreadPercents([1, 1, 1], 100), [34, 33, 33]);
  assert.deepEqual(spreadPercents([0.24, 0.23, 0.21, 0.06], 34), [11, 10, 10, 3]);
  assert.deepEqual(spreadPercents([0, 0], 50), [25, 25]);
  assert.deepEqual(spreadPercents([], 100), []);
  for (const total of [0, 1, 7, 99, 100]) {
    const parts = spreadPercents([0.3, 0.29, 0.2, 0.11, 0.1], total);
    assert.equal(
      parts.reduce((a, b) => a + b, 0),
      total,
    );
  }
});

test('moving one weight rescales the other included personas to 100%', () => {
  const list = personas(['a', 0.26], ['b', 0.24], ['c', 0.23], ['d', 0.21], ['e', 0.06]);
  const changes = personaWeightChanges(list, 'a', 66);
  assert.equal(changes[0]?.personaId, 'a');
  assert.deepEqual(after(list, changes), { a: 66, b: 11, c: 10, d: 10, e: 3 });
  assert.equal(enabledTotal(list, changes), 100);
});

test('left-out personas keep their weight and take no share', () => {
  const list = personas(['a', 0.5], ['b', 0.5], ['off', 0.2, false]);
  const changes = personaWeightChanges(list, 'a', 70);
  assert.deepEqual(after(list, changes), { a: 70, b: 30, off: 20 });
  assert.equal(
    changes.find((c) => c.personaId === 'off'),
    undefined,
  );
});

test('the only included persona stays at 100%', () => {
  const list = personas(['a', 1], ['off', 0.3, false]);
  assert.deepEqual(after(list, personaWeightChanges(list, 'a', 40)), { a: 100, off: 30 });
});

test('a commit that changes nothing saves nothing', () => {
  assert.deepEqual(personaWeightChanges(personas(['a', 0.6], ['b', 0.4]), 'a', 60), []);
  // Same value, but the others are off 100%: they still get rebalanced.
  const list = personas(['a', 0.6], ['b', 0.6]);
  assert.deepEqual(after(list, personaWeightChanges(list, 'a', 60)), { a: 60, b: 40 });
});

test('a left-out persona cannot be weighted', () => {
  assert.deepEqual(personaWeightChanges(personas(['a', 0.5, false], ['b', 0.5]), 'a', 80), []);
});

test('others at 0% share the rest equally', () => {
  const list = personas(['a', 1], ['b', 0], ['c', 0]);
  assert.deepEqual(after(list, personaWeightChanges(list, 'a', 50)), { a: 50, b: 25, c: 25 });
});

test('leaving a persona out gives its share to the others', () => {
  const list = personas(['a', 0.4], ['b', 0.3], ['c', 0.3]);
  const changes = personaToggleChanges(list, 'a', false);
  assert.deepEqual(changes[0], { personaId: 'a', enabled: false });
  assert.deepEqual(after(list, changes), { a: 40, b: 50, c: 50 });
  assert.equal(enabledTotal(list, changes), 100);
});

test('including a persona brings back its weight and shrinks the others', () => {
  const list = personas(['a', 0.4, false], ['b', 0.5], ['c', 0.5]);
  const changes = personaToggleChanges(list, 'a', true);
  assert.deepEqual(changes[0], { personaId: 'a', enabled: true });
  assert.deepEqual(after(list, changes), { a: 40, b: 30, c: 30 });
  assert.equal(enabledTotal(list, changes), 100);
});

test('a persona included at 0% gets an equal share', () => {
  const list = personas(['a', 0, false], ['b', 0.5], ['c', 0.5]);
  assert.deepEqual(after(list, personaToggleChanges(list, 'a', true)), { a: 33, b: 34, c: 33 });
});

test('the first persona included takes 100%', () => {
  const list = personas(['a', 0.2, false], ['b', 0.3, false]);
  assert.deepEqual(personaToggleChanges(list, 'a', true), [
    { personaId: 'a', enabled: true, weight: 1 },
  ]);
});
