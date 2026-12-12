import { Algorithm, hash, verify } from '@node-rs/argon2';
import { Inject, Injectable } from '@nestjs/common';
import type { LoginBody, Me, SignupBody } from '@omnirecord/contracts';
import { randomUUID } from 'node:crypto';
import { API_ENV, type ApiEnv } from '../config/env';
import { ApiError, conflict, unauthorized } from '../common/errors';
import { randomSecret, sha256Hex } from '../common/crypto';
import { InvitationsService } from '../orgs/invitations.service';
import { PrismaService } from '../prisma/prisma.service';
import { REFRESH_TTL_S, decideRefresh, signAccessToken } from './tokens';

export interface ClientMeta {
  userAgent: string | null;
  ipHash: string;
}

export interface IssuedTokens {
  accessToken: string;
  refreshToken: string;
}

const ARGON = { algorithm: Algorithm.Argon2id } as const;
const WRONG = 'Wrong email or password.';

@Injectable()
export class AuthService {
  /** Verified against when the email is unknown, so both paths take the same time. */
  private readonly dummyHash = hash(randomSecret(), ARGON);

  constructor(
    private readonly prisma: PrismaService,
    private readonly invitations: InvitationsService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {}

  hashPassword(password: string): Promise<string> {
    return hash(password, ARGON);
  }

  /**
   * Open sign-up only while ALLOW_SIGNUP is on. An invite link works either way: the account and its
   * membership are created in one transaction, so a bad or mismatched invite creates nothing.
   */
  async signup(body: SignupBody, meta: ClientMeta): Promise<IssuedTokens> {
    if (!this.env.ALLOW_SIGNUP && !body.inviteToken)
      throw new ApiError(403, 'signup_closed', 'Sign-up is closed on this server.');
    const exists = await this.prisma.user.findUnique({ where: { email: body.email } });
    if (exists) throw conflict('email_taken', 'An account with this email already exists.');
    const passwordHash = await this.hashPassword(body.password);
    let joinedOrg: string | null = null;
    const user = await this.prisma.$transaction(async (tx) => {
      const created = await tx.user.create({
        data: {
          email: body.email,
          displayName: body.displayName,
          passwordHash,
          lastLoginAt: new Date(),
        },
      });
      if (body.inviteToken)
        joinedOrg = (await this.invitations.acceptIn(tx, body.inviteToken, created)).orgId;
      return created;
    });
    if (joinedOrg) this.invitations.announceJoin(joinedOrg, user.displayName);
    return this.issue(user.id, randomUUID(), meta);
  }

  async login(body: LoginBody, meta: ClientMeta): Promise<IssuedTokens> {
    const user = await this.prisma.user.findUnique({ where: { email: body.email } });
    const ok = await verify(user?.passwordHash ?? (await this.dummyHash), body.password).catch(
      () => false,
    );
    if (!user || !ok || user.disabledAt) throw new ApiError(401, 'invalid_credentials', WRONG);
    await this.prisma.user.update({ where: { id: user.id }, data: { lastLoginAt: new Date() } });
    return this.issue(user.id, randomUUID(), meta);
  }

  /** Rotates the refresh token. A reused token revokes its whole family. */
  async refresh(raw: string | undefined, meta: ClientMeta): Promise<IssuedTokens> {
    const now = new Date();
    const row = raw
      ? await this.prisma.refreshToken.findUnique({
          where: { tokenHash: sha256Hex(raw) },
          include: { user: { select: { disabledAt: true } } },
        })
      : null;
    const decision = decideRefresh(
      row && {
        expiresAt: row.expiresAt,
        revokedAt: row.revokedAt,
        replacedById: row.replacedById,
        userDisabled: !!row.user.disabledAt,
      },
      now,
    );
    if (decision.kind === 'reuse') {
      await this.revokeFamily(row!.familyId);
      throw unauthorized('Your session ended. Sign in again.');
    }
    if (decision.kind === 'reject') {
      if (decision.revokeFamily && row) await this.revokeFamily(row.familyId);
      throw unauthorized('Your session ended. Sign in again.');
    }
    const next = this.newRefresh(row!.userId, row!.familyId, meta, now);
    const rotated = await this.prisma.$transaction(async (tx) => {
      // Conditional update: of two concurrent refreshes with the same token, only one wins.
      const won = await tx.refreshToken.updateMany({
        where: { id: row!.id, revokedAt: null, replacedById: null },
        data: { revokedAt: now, replacedById: next.data.id },
      });
      if (won.count !== 1) return false;
      await tx.refreshToken.create({ data: next.data });
      return true;
    });
    if (!rotated) {
      await this.revokeFamily(row!.familyId);
      throw unauthorized('Your session ended. Sign in again.');
    }
    return {
      accessToken: signAccessToken(
        this.env.JWT_SECRET,
        row!.userId,
        Math.floor(now.getTime() / 1000),
      ),
      refreshToken: next.raw,
    };
  }

  async logout(raw: string | undefined): Promise<void> {
    if (!raw) return;
    const row = await this.prisma.refreshToken.findUnique({
      where: { tokenHash: sha256Hex(raw) },
      select: { familyId: true },
    });
    if (row) await this.revokeFamily(row.familyId);
  }

  async me(userId: string): Promise<Me> {
    const user = await this.prisma.user.findUnique({
      where: { id: userId },
      include: {
        memberships: { include: { org: true }, orderBy: { createdAt: 'asc' } },
      },
    });
    if (!user || user.disabledAt) throw unauthorized();
    return {
      user: { id: user.id, email: user.email, displayName: user.displayName },
      memberships: user.memberships.map((m) => ({
        orgId: m.orgId,
        orgName: m.org.name,
        role: m.role,
      })),
    };
  }

  private async revokeFamily(familyId: string): Promise<void> {
    await this.prisma.refreshToken.updateMany({
      where: { familyId, revokedAt: null },
      data: { revokedAt: new Date() },
    });
  }

  private newRefresh(userId: string, familyId: string, meta: ClientMeta, now: Date) {
    const raw = randomSecret();
    return {
      raw,
      data: {
        id: randomUUID(),
        userId,
        familyId,
        tokenHash: sha256Hex(raw),
        expiresAt: new Date(now.getTime() + REFRESH_TTL_S * 1000),
        userAgent: meta.userAgent?.slice(0, 300) ?? null,
        ipHash: meta.ipHash,
      },
    };
  }

  private async issue(userId: string, familyId: string, meta: ClientMeta): Promise<IssuedTokens> {
    const now = new Date();
    const next = this.newRefresh(userId, familyId, meta, now);
    await this.prisma.refreshToken.create({ data: next.data });
    return {
      accessToken: signAccessToken(this.env.JWT_SECRET, userId, Math.floor(now.getTime() / 1000)),
      refreshToken: next.raw,
    };
  }
}
