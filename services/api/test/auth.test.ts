import assert from 'node:assert/strict';
import { createHmac, randomBytes } from 'node:crypto';
import { describe, it } from 'node:test';
import {
  ACCESS_TTL_S,
  decideRefresh,
  originAllowed,
  signAccessToken,
  verifyAccessToken,
} from '../src/auth/tokens';
import { parseCookies, serializeCookie } from '../src/common/cookies';
import {
  base62Token,
  decryptSecret,
  encryptSecret,
  hashIp,
  isBase62Token,
} from '../src/common/crypto';
import { SlidingWindowLimiter } from '../src/common/rate-limit';

const secret = randomBytes(32).toString('base64url');
const user = '3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10';
const now = 1_800_000_000;
const b64 = (o: object) => Buffer.from(JSON.stringify(o)).toString('base64url');

describe('access tokens', () => {
  it('round-trips and lives 15 minutes', () => {
    const t = signAccessToken(secret, user, now);
    const claims = verifyAccessToken(secret, t, now + 60);
    assert.equal(claims?.sub, user);
    assert.equal(claims?.exp, now + ACCESS_TTL_S);
    assert.equal(verifyAccessToken(secret, t, now + ACCESS_TTL_S), null);
  });

  it('rejects another secret, a tampered payload and garbage', () => {
    const t = signAccessToken(secret, user, now);
    assert.equal(verifyAccessToken('x'.repeat(40), t, now), null);
    const [h, , s] = t.split('.');
    const forged = `${h}.${b64({ sub: 'someone-else', iat: now, exp: now + 900, typ: 'access' })}.${s}`;
    assert.equal(verifyAccessToken(secret, forged, now), null);
    assert.equal(verifyAccessToken(secret, 'not.a.jwt', now), null);
    assert.equal(verifyAccessToken(secret, '', now), null);
  });

  it('rejects alg=none and other headers, even when correctly "signed"', () => {
    const payload = b64({ sub: user, iat: now, exp: now + 900, typ: 'access' });
    const none = `${b64({ alg: 'none', typ: 'JWT' })}.${payload}.`;
    assert.equal(verifyAccessToken(secret, none, now), null);
    const h512 = b64({ alg: 'HS512', typ: 'JWT' });
    const sig = createHmac('sha256', secret).update(`${h512}.${payload}`).digest('base64url');
    assert.equal(verifyAccessToken(secret, `${h512}.${payload}.${sig}`, now), null);
  });

  it('rejects tokens of another type', () => {
    const header = signAccessToken(secret, user, now).split('.')[0]!;
    const payload = b64({ sub: user, iat: now, exp: now + 900, typ: 'refresh' });
    const sig = createHmac('sha256', secret).update(`${header}.${payload}`).digest('base64url');
    assert.equal(verifyAccessToken(secret, `${header}.${payload}.${sig}`, now), null);
  });
});

describe('refresh-family rules', () => {
  const at = new Date('2026-12-12T12:00:00Z');
  const fresh = {
    expiresAt: new Date('2026-12-20T00:00:00Z'),
    revokedAt: null,
    replacedById: null,
    userDisabled: false,
  };

  it('rotates a fresh token', () => {
    assert.deepEqual(decideRefresh(fresh, at), { kind: 'rotate' });
  });

  it('treats a used (rotated) token as reuse: the family gets revoked', () => {
    assert.deepEqual(decideRefresh({ ...fresh, replacedById: 'next' }, at), { kind: 'reuse' });
    assert.deepEqual(decideRefresh({ ...fresh, revokedAt: at }, at), { kind: 'reuse' });
  });

  it('rejects unknown and expired tokens without touching a family', () => {
    assert.deepEqual(decideRefresh(null, at), {
      kind: 'reject',
      reason: 'unknown',
      revokeFamily: false,
    });
    assert.deepEqual(decideRefresh({ ...fresh, expiresAt: at }, at), {
      kind: 'reject',
      reason: 'expired',
      revokeFamily: false,
    });
  });

  it('a disabled user cannot refresh, and the family is revoked', () => {
    assert.deepEqual(decideRefresh({ ...fresh, userDisabled: true }, at), {
      kind: 'reject',
      reason: 'disabled',
      revokeFamily: true,
    });
  });

  it('checks the Origin of a refresh against the app origins', () => {
    const allowed = ['http://localhost:5174', 'https://admin.example.com/'];
    assert.equal(originAllowed('http://localhost:5174', allowed), true);
    assert.equal(originAllowed('https://ADMIN.example.com', allowed), true);
    assert.equal(originAllowed('http://localhost:5175.evil.com', allowed), false);
    assert.equal(originAllowed('null', allowed), false);
    assert.equal(originAllowed(undefined, allowed), false);
  });
});

describe('cookies', () => {
  it('serializes the refresh cookie with the required flags', () => {
    const c = serializeCookie('omni_rt', 'abc', {
      maxAgeS: 60,
      path: '/v1/auth',
      httpOnly: true,
      secure: false,
      sameSite: 'Strict',
    });
    assert.match(c, /^omni_rt=abc; Path=\/v1\/auth; Max-Age=60; HttpOnly; SameSite=Strict$/);
  });

  it('parses a Cookie header, first value wins', () => {
    assert.deepEqual(parseCookies('a=1; omni_rt=x%2Fy; a=2; junk'), { a: '1', omni_rt: 'x/y' });
    assert.deepEqual(parseCookies(undefined), {});
  });
});

describe('link tokens and secrets', () => {
  it('makes 22-character base62 tokens', () => {
    const tokens = new Set(Array.from({ length: 200 }, () => base62Token()));
    assert.equal(tokens.size, 200);
    for (const t of tokens) assert.ok(isBase62Token(t), t);
    assert.equal(isBase62Token('short'), false);
    assert.equal(isBase62Token('a'.repeat(21) + '-'), false);
  });

  it('encrypts link tokens so members can show the QR again, and detects tampering', () => {
    const key = randomBytes(32);
    const enc = encryptSecret(key, 'k7Q2sV9xSeLeNeAbCdEfGh');
    assert.notEqual(enc, encryptSecret(key, 'k7Q2sV9xSeLeNeAbCdEfGh'), 'random IV');
    assert.equal(decryptSecret(key, enc), 'k7Q2sV9xSeLeNeAbCdEfGh');
    const parts = enc.split('.');
    parts[2] = Buffer.from('tampered').toString('base64url');
    assert.throws(() => decryptSecret(key, parts.join('.')));
    assert.throws(() => decryptSecret(randomBytes(32), enc));
  });

  it('hashes IPs with the salt, never storing them', () => {
    assert.equal(hashIp('salt-one', '10.0.0.1'), hashIp('salt-one', '10.0.0.1'));
    assert.notEqual(hashIp('salt-one', '10.0.0.1'), hashIp('salt-two', '10.0.0.1'));
    assert.doesNotMatch(hashIp('salt-one', '10.0.0.1'), /10\.0\.0\.1/);
  });
});

describe('rate limiter', () => {
  it('allows up to the limit inside the window, then reports when to retry', () => {
    const l = new SlidingWindowLimiter();
    const rule = { limit: 3, windowMs: 1000 };
    assert.equal(l.hit('k', rule, 0).allowed, true);
    assert.equal(l.hit('k', rule, 100).allowed, true);
    assert.equal(l.hit('k', rule, 200).allowed, true);
    const blocked = l.hit('k', rule, 300);
    assert.deepEqual(blocked, { allowed: false, retryAfterMs: 700 });
    assert.equal(l.hit('other', rule, 300).allowed, true, 'keys are independent');
    assert.equal(l.hit('k', rule, 1001).allowed, true, 'the oldest hit left the window');
  });

  it('prunes idle keys', () => {
    const l = new SlidingWindowLimiter();
    l.hit('a', { limit: 1, windowMs: 10 }, 0);
    l.hit('b', { limit: 1, windowMs: 10 }, 500);
    l.prune(1000, 600);
    assert.equal(l.size, 1);
  });
});
