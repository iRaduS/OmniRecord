import { createHmac, timingSafeEqual } from 'node:crypto';

/** Signatures older or newer than this are rejected (docs/contracts/README.md). */
export const SIGNATURE_TOLERANCE_S = 300;

/**
 * Checks `X-OmniRecord-Signature: t=<unix s>,v1=<hex HMAC-SHA256(secret, "<t>." + raw body)>` over
 * the exact bytes received.
 */
export function verifySignature(
  secret: string,
  rawBody: Buffer,
  header: string | undefined,
  nowS: number,
): boolean {
  if (!header) return false;
  const parts = Object.fromEntries(
    header.split(',').map((p) => {
      const i = p.indexOf('=');
      return [p.slice(0, i).trim(), p.slice(i + 1).trim()];
    }),
  );
  const t = Number(parts.t);
  if (!Number.isInteger(t) || Math.abs(nowS - t) > SIGNATURE_TOLERANCE_S) return false;
  if (!/^[0-9a-f]{64}$/.test(parts.v1 ?? '')) return false;
  const expected = createHmac('sha256', secret)
    .update(Buffer.concat([Buffer.from(`${t}.`), rawBody]))
    .digest();
  return timingSafeEqual(expected, Buffer.from(parts.v1!, 'hex'));
}
