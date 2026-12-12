import { createHmac } from 'node:crypto';
import { safeEqual } from '../common/crypto';

/**
 * Access tokens: HS256 JWTs that live 15 minutes and stay in the admin's memory. Only HS256 with our
 * secret is accepted; the header is fixed, so there is no algorithm to negotiate.
 */
export const ACCESS_TTL_S = 15 * 60;
export const REFRESH_TTL_S = 14 * 24 * 60 * 60;
export const REFRESH_COOKIE = 'omni_rt';
export const REFRESH_COOKIE_PATH = '/v1/auth';

export interface AccessClaims {
  sub: string;
  iat: number;
  exp: number;
  typ: 'access';
}

const HEADER = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
const sign = (secret: string, data: string) =>
  createHmac('sha256', secret).update(data).digest('base64url');

export function signAccessToken(secret: string, userId: string, nowS: number): string {
  const claims: AccessClaims = { sub: userId, iat: nowS, exp: nowS + ACCESS_TTL_S, typ: 'access' };
  const body = `${HEADER}.${Buffer.from(JSON.stringify(claims)).toString('base64url')}`;
  return `${body}.${sign(secret, body)}`;
}

/** The claims, or null for anything malformed, forged, expired or not an access token. */
export function verifyAccessToken(
  secret: string,
  token: string,
  nowS: number,
): AccessClaims | null {
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [header, payload, signature] = parts as [string, string, string];
  if (header !== HEADER) return null;
  if (!safeEqual(signature, sign(secret, `${header}.${payload}`))) return null;
  let claims: Partial<AccessClaims>;
  try {
    claims = JSON.parse(
      Buffer.from(payload, 'base64url').toString('utf8'),
    ) as Partial<AccessClaims>;
  } catch {
    return null;
  }
  if (claims.typ !== 'access' || typeof claims.sub !== 'string' || !claims.sub) return null;
  if (typeof claims.exp !== 'number' || claims.exp <= nowS) return null;
  if (typeof claims.iat !== 'number' || claims.iat > nowS + 60) return null;
  return claims as AccessClaims;
}

/** What the database knows about a presented refresh token. */
export interface RefreshTokenState {
  expiresAt: Date;
  revokedAt: Date | null;
  replacedById: string | null;
  userDisabled: boolean;
}

export type RefreshDecision =
  | { kind: 'rotate' }
  /** A rotated or revoked token came back: someone holds a copy. Revoke the whole family. */
  | { kind: 'reuse' }
  | { kind: 'reject'; reason: 'unknown' | 'expired' | 'disabled'; revokeFamily: boolean };

/**
 * Refresh-family rules (ADR-0002). Pure: each token works once; presenting a used one revokes the
 * family; a disabled user can't refresh (and their family is revoked).
 */
export function decideRefresh(token: RefreshTokenState | null, now: Date): RefreshDecision {
  if (!token) return { kind: 'reject', reason: 'unknown', revokeFamily: false };
  if (token.revokedAt || token.replacedById) return { kind: 'reuse' };
  if (token.userDisabled) return { kind: 'reject', reason: 'disabled', revokeFamily: true };
  if (token.expiresAt.getTime() <= now.getTime())
    return { kind: 'reject', reason: 'expired', revokeFamily: false };
  return { kind: 'rotate' };
}

/** The `Origin` header of a refresh must be one of the app origins (CSRF defence on the cookie). */
export function originAllowed(origin: string | undefined, allowed: readonly string[]): boolean {
  if (!origin) return false;
  const normalised = origin.replace(/\/+$/, '').toLowerCase();
  return allowed.some((a) => a.replace(/\/+$/, '').toLowerCase() === normalised);
}
