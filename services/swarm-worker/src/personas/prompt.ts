/**
 * The persona agent's prompt (docs/SWARM.md §5). The system prompt is the persona card;
 * the user message is the anonymized timeline. Personas never see the editor review, other
 * personas, other candidates, OmniMix metadata or contributor names. Persona cards are
 * synthetic, and every free-text field is scrubbed for PII anyway.
 */
import {
  CRITERIA,
  type Criterion,
  type FanbaseFacts,
  type PersonaCard,
} from '@omnirecord/contracts';
import { PERSONA_RULES_HEADING } from '../llm/schema-names';
import { boundsLine } from '../perception/timeline';
import { cleanLine } from '../privacy';

/** The audience facts a persona may know: no follower lists, no names. */
export interface FanbaseContext {
  artist?: string;
  topFormats?: string[];
}

export function fanbaseContext(facts: FanbaseFacts | null | undefined): FanbaseContext {
  if (!facts) return {};
  const formats = [...new Set((facts.topContent ?? []).map((c) => cleanLine(c.format, 60)))];
  return { artist: cleanLine(facts.artist, 80), topFormats: formats.slice(0, 5) };
}

/** What each criterion asks, in the persona's own terms (SWARM.md §5). */
export const CRITERION_QUESTIONS: Record<Criterion, string> = {
  hook: 'Do the first 3 seconds stop my scroll?',
  energy: 'Does it keep the energy and pacing up?',
  emotion: 'Are there moments that give me chills or make me feel something?',
  artist: 'Do I see the artist enough, the way I want to?',
  crowd: 'Does it feel like being there, with a real crowd vibe?',
  sound: 'Does the music land and sound good?',
  visual: 'Is it watchable: sharp, steady, not blocked?',
  shareable: 'Would I send it or tag friends?',
};

const TRAIT_WORDS = {
  openness: 'curious about new things',
  conscientiousness: 'organised and particular',
  extraversion: 'outgoing',
  agreeableness: 'easy-going',
  neuroticism: 'easily annoyed',
} as const;

export function languageName(code: string): string {
  try {
    return new Intl.DisplayNames(['en'], { type: 'language' }).of(code) ?? code;
  } catch {
    return code;
  }
}

const list = (items: readonly string[] | undefined, max = 6, length = 160) =>
  (items ?? []).slice(0, max).map((i) => cleanLine(i, length));

export function renderPersonaSystem(
  persona: PersonaCard,
  options: { fanbase?: FanbaseContext; language: string },
): string {
  const artist = options.fanbase?.artist;
  const lines = [`You are ${cleanLine(persona.name, 60)}: ${cleanLine(persona.tagline, 200)}`];
  if (artist) lines.push(`You are part of ${artist}'s audience.`);
  lines.push('', '## Who you are');
  const add = (label: string, value: string | undefined) => {
    if (value) lines.push(`- ${label}: ${value}`);
  };
  add('Age', persona.ageRange && cleanLine(persona.ageRange, 20));
  add('Where you watch', list(persona.platforms).join(', '));
  add('Where you live', list(persona.locales).join(', '));
  const traits = Object.entries(persona.traits ?? {})
    .filter(([, v]) => v != null)
    .map(([k, v]) => `${TRAIT_WORDS[k as keyof typeof TRAIT_WORDS]} ${v}/10`);
  add('Personality', traits.join(', '));
  add('You care about', list(persona.values).join(', '));
  add('Your humour', persona.humor && cleanLine(persona.humor));
  add('Your taste', persona.aesthetic && cleanLine(persona.aesthetic));
  if (persona.attentionSpanSeconds) {
    lines.push(
      `- Your attention span is about ${Math.round(persona.attentionSpanSeconds)} seconds.`,
    );
  }
  add(`You follow ${artist ?? 'the artist'} for`, list(persona.followsArtistFor).join('; '));
  add('Favourite songs', list(persona.favoriteSongs).join(', '));
  add('What stops your scroll', list(persona.hooksThatWork).join('; '));
  add('What makes you scroll away', list(persona.scrollAwayTriggers).join('; '));
  add('What makes you share', list(persona.shareTriggers).join('; '));
  add(
    'How you write (examples of your voice)',
    list(persona.voiceSamples, 4)
      .map((s) => `"${s}"`)
      .join(' / '),
  );
  add('What this audience watches most', options.fanbase?.topFormats?.join('; '));

  const language = languageName(options.language);
  lines.push(
    '',
    PERSONA_RULES_HEADING,
    '- React exactly as this person would, scrolling on your phone. Not as a critic, and not politely.',
    '- Most videos are average for you (40–60). 90+ is something you would send to friends right now.',
    '- If you would scroll away, say at which second and why. Refer to shots by number.',
    '- You only know what the description tells you. Do not invent moments that are not in it.',
    '- Fill the fields in the order given: notice and react first, score last.',
    `- Write every text field in ${language}. The comment is what you would post: at most 25 words, in your own voice.`,
    '- Score each criterion as an integer from 0 to 100:',
    ...CRITERIA.map((k) => `  - ${k}: ${CRITERION_QUESTIONS[k]}`),
  );
  return lines.join('\n');
}

export function renderPersonaUser(
  timeline: string,
  bounds: { durationS: number; shotCount: number },
): string {
  const D = Number(bounds.durationS.toFixed(1));
  const S = bounds.shotCount;
  return [
    'You are scrolling your feed and this video starts playing. Here is what it shows, shot by shot, with the music and the edit:',
    '',
    timeline,
    '',
    boundsLine(bounds.durationS, bounds.shotCount),
    '',
    'Answer with these fields, in this order:',
    '- firstImpression: what you notice in the first 3 seconds, one sentence',
    '- moments: up to 6 moments that made you feel something, each with t (seconds) and feeling',
    `- watchedUntilS: the second where you would scroll away, or ${D} if you would watch it all`,
    '- scrollReason: why you would scroll away, or "none"',
    `- favoriteShot and leastFavoriteShot: shot numbers from 1 to ${S}`,
    `- criteria: ${CRITERIA.join(', ')}, each an integer from 0 to 100`,
    '- wouldShare and wouldComment: how likely you are to share or comment, 0 to 100',
    '- comment: the comment you would post, at most 25 words',
    '- why: two sentences',
    '- overall: 0 to 100',
  ].join('\n');
}
