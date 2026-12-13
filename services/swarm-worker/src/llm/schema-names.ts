/** Names sent with structured-output requests; the fake backend answers by name. */
export const SCHEMA_NAMES = {
  verdict: 'persona_verdict',
  editorReview: 'editor_review',
  perception: 'shot_perception',
} as const;

/**
 * Heading that separates the persona card from the rules every persona shares in the
 * persona system prompt. The fake backend reads a persona's interests only above it.
 */
export const PERSONA_RULES_HEADING = '## How to react';
