import {
  createCipheriv,
  createDecipheriv,
  createHash,
  createHmac,
  randomBytes,
  randomInt,
  timingSafeEqual,
} from 'node:crypto';

export const sha256Hex = (value: string) => createHash('sha256').update(value).digest('hex');

/** Opaque secrets (refresh and submission tokens): 32 random bytes, base64url. */
export const randomSecret = (bytes = 32) => randomBytes(bytes).toString('base64url');

const BASE62 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';

/** Upload-link tokens: 22 base62 characters from a CSPRNG (~131 bits), short enough for a QR code. */
export function base62Token(length = 22): string {
  let out = '';
  for (let i = 0; i < length; i++) out += BASE62[randomInt(62)];
  return out;
}

export const isBase62Token = (value: string, length = 22) =>
  value.length === length && /^[0-9A-Za-z]+$/.test(value);

/**
 * AES-256-GCM, so members can show a link's QR again without storing the token in clear.
 * Format: `v1.<iv>.<ciphertext>.<tag>`, each part base64url.
 */
export function encryptSecret(key: Buffer, plaintext: string): string {
  const iv = randomBytes(12);
  const cipher = createCipheriv('aes-256-gcm', key, iv);
  const ct = Buffer.concat([cipher.update(plaintext, 'utf8'), cipher.final()]);
  const tag = cipher.getAuthTag();
  return ['v1', iv, ct, tag]
    .map((p) => (typeof p === 'string' ? p : p.toString('base64url')))
    .join('.');
}

export function decryptSecret(key: Buffer, encoded: string): string {
  const [version, iv, ct, tag] = encoded.split('.');
  if (version !== 'v1' || !iv || !ct || !tag) throw new Error('unknown secret format');
  const decipher = createDecipheriv('aes-256-gcm', key, Buffer.from(iv, 'base64url'));
  decipher.setAuthTag(Buffer.from(tag, 'base64url'));
  return Buffer.concat([decipher.update(Buffer.from(ct, 'base64url')), decipher.final()]).toString(
    'utf8',
  );
}

/** IPs are only ever stored or used as keys in this salted form (CLAUDE.md, fan PII). */
export const hashIp = (salt: string, ip: string) =>
  createHmac('sha256', salt).update(ip).digest('hex');

export function safeEqual(a: string, b: string): boolean {
  const ab = Buffer.from(a);
  const bb = Buffer.from(b);
  return ab.length === bb.length && timingSafeEqual(ab, bb);
}
