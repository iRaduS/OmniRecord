/**
 * Last line of defence before text reaches an LLM: fan PII must never go there (CLAUDE.md).
 * Persona cards are synthetic and shot captions describe video, but a caption can still read
 * a watermark ("@ana.pop") or a URL off the screen, so every free-text field is scrubbed.
 */
const EMAIL = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi;
const LINK = /\b(?:https?:\/\/|www\.)\S+/gi;
const HANDLE = /(^|[^\w@])@[A-Za-z0-9_](?:[A-Za-z0-9_.]{0,28}[A-Za-z0-9_])?/g;
const PHONE = /\+?\d[\d\s().-]{7,}\d/g;

export function scrubPii(text: string): string {
  return text
    .replace(EMAIL, '[email]')
    .replace(LINK, '[link]')
    .replace(HANDLE, '$1[handle]')
    .replace(PHONE, '[number]');
}

/** Scrub, collapse whitespace and cap the length of one line of free text. */
export function cleanLine(text: string, maxLength = 240): string {
  const line = scrubPii(text).replace(/\s+/g, ' ').trim();
  return line.length > maxLength ? `${line.slice(0, maxLength - 1)}…` : line;
}
