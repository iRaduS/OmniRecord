import {
  CreateInvitationBodySchema,
  InviteTokenSchema,
  SignupBodySchema,
} from '@omnirecord/contracts';
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { randomSecret } from '../src/common/crypto';
import { INVITE_TTL_MS, inviteProblem, inviteStatus } from '../src/orgs/invitations.service';

const now = new Date('2026-12-12T18:00:00Z');
const later = new Date(now.getTime() + 60_000);
const earlier = new Date(now.getTime() - 60_000);

describe('invite status', () => {
  it('is pending until it expires', () => {
    assert.equal(
      inviteStatus({ acceptedAt: null, revokedAt: null, expiresAt: later }, now),
      'pending',
    );
    assert.equal(
      inviteStatus({ acceptedAt: null, revokedAt: null, expiresAt: now }, now),
      'expired',
    );
    assert.equal(
      inviteStatus({ acceptedAt: null, revokedAt: null, expiresAt: earlier }, now),
      'expired',
    );
  });

  it('lets accepted and revoked win over expiry', () => {
    assert.equal(
      inviteStatus({ acceptedAt: earlier, revokedAt: null, expiresAt: earlier }, now),
      'accepted',
    );
    assert.equal(
      inviteStatus({ acceptedAt: null, revokedAt: earlier, expiresAt: earlier }, now),
      'revoked',
    );
  });

  it('explains every state that blocks the link, and nothing for a pending one', () => {
    assert.equal(inviteProblem('pending'), null);
    assert.equal(inviteProblem('accepted')?.code, 'invite_used');
    assert.equal(inviteProblem('revoked')?.code, 'invite_revoked');
    assert.equal(inviteProblem('expired')?.code, 'invite_expired');
  });

  it('lasts two weeks', () => {
    assert.equal(INVITE_TTL_MS, 14 * 24 * 60 * 60 * 1000);
  });
});

describe('invite contracts', () => {
  it('accepts the tokens the API issues and rejects anything else', () => {
    for (let i = 0; i < 20; i++) assert.ok(InviteTokenSchema.safeParse(randomSecret(32)).success);
    for (const bad of ['', 'short', 'has spaces in it but is long enough to pass', 'x'.repeat(65)])
      assert.equal(InviteTokenSchema.safeParse(bad).success, false, bad);
  });

  it('lowercases invited emails and defaults the role to member', () => {
    const body = CreateInvitationBodySchema.parse({ email: 'Jany@Example.COM' });
    assert.deepEqual(body, { email: 'jany@example.com', role: 'member' });
  });

  it('carries an optional invite token on sign-up', () => {
    const base = { email: 'a@b.co', password: 'longenough', displayName: 'A' };
    assert.ok(SignupBodySchema.safeParse(base).success);
    assert.ok(SignupBodySchema.safeParse({ ...base, inviteToken: randomSecret(32) }).success);
    assert.equal(SignupBodySchema.safeParse({ ...base, inviteToken: 'nope' }).success, false);
  });
});
