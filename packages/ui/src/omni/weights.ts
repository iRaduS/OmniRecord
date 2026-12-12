/**
 * Persona weights as the organizer edits them: the personas included in the Swarm always add up
 * to 100%. Moving one weight, or including or leaving out a persona, rescales the other included
 * ones in proportion. Everything is in whole percents, like the sliders, so the numbers on screen
 * add up exactly.
 */

export interface WeightedPersona {
  id: string;
  enabled: boolean;
  /** 0–1 */
  weight: number;
}

/** What to save for one persona. The persona the organizer touched comes first. */
export interface PersonaChange {
  personaId: string;
  enabled?: boolean;
  /** 0–1 */
  weight?: number;
}

const toPercent = (weight: number) => Math.min(100, Math.max(0, Math.round(weight * 100)));

/**
 * Splits `total` whole percents in proportion to `shares`, with the largest remainders rounded up
 * so the parts add up to `total` exactly. Equal parts when every share is 0.
 */
export function spreadPercents(shares: number[], total: number): number[] {
  if (shares.length === 0) return [];
  const positive = shares.map((s) => Math.max(0, s));
  const sum = positive.reduce((a, b) => a + b, 0);
  const exact = positive.map((s) => (sum > 0 ? (s / sum) * total : total / shares.length));
  const parts = exact.map(Math.floor);
  let left = total - parts.reduce((a, b) => a + b, 0);
  const byRemainder = exact
    .map((x, i) => ({ i, rest: x - Math.floor(x) }))
    .sort((a, b) => b.rest - a.rest || a.i - b.i);
  for (const { i } of byRemainder) {
    if (left <= 0) break;
    parts[i] = (parts[i] ?? 0) + 1;
    left -= 1;
  }
  return parts;
}

/** Gives `rest` percent to `others` in proportion to their weights; lists only real changes. */
function share(others: WeightedPersona[], rest: number): PersonaChange[] {
  const parts = spreadPercents(
    others.map((o) => o.weight),
    rest,
  );
  return others.flatMap((o, i) => {
    const weight = (parts[i] ?? 0) / 100;
    return Math.abs(weight - o.weight) > 1e-9 ? [{ personaId: o.id, weight }] : [];
  });
}

/**
 * One persona's weight is set to `percent`; the other included personas share the rest. Empty when
 * nothing changes.
 */
export function personaWeightChanges(
  personas: WeightedPersona[],
  id: string,
  percent: number,
): PersonaChange[] {
  const target = personas.find((p) => p.id === id);
  if (!target?.enabled) return [];
  const others = personas.filter((p) => p.enabled && p.id !== id);
  // The only persona in the Swarm carries all of it.
  const own = others.length ? Math.min(100, Math.max(0, Math.round(percent))) : 100;
  const rest = share(others, 100 - own);
  // Nothing moved (a click on the thumb also commits): nothing to save.
  if (rest.length === 0 && Math.abs(own / 100 - target.weight) < 1e-9) return [];
  return [{ personaId: id, weight: own / 100 }, ...rest];
}

/**
 * One persona is included or left out. Left out, it keeps its weight for later and the rest share
 * 100%. Included, it comes back with its old weight (an equal share if that was 0) and the others
 * share what is left.
 */
export function personaToggleChanges(
  personas: WeightedPersona[],
  id: string,
  enabled: boolean,
): PersonaChange[] {
  const target = personas.find((p) => p.id === id);
  if (!target) return [];
  const others = personas.filter((p) => p.enabled && p.id !== id);
  if (!enabled) return [{ personaId: id, enabled }, ...share(others, 100)];
  if (others.length === 0) return [{ personaId: id, enabled, weight: 1 }];
  const own = toPercent(target.weight) || Math.round(100 / (others.length + 1));
  const first: PersonaChange = { personaId: id, enabled };
  if (Math.abs(own / 100 - target.weight) > 1e-9) first.weight = own / 100;
  return [first, ...share(others, 100 - own)];
}
