import { Inject, Injectable } from '@nestjs/common';
import type {
  CreateInvitationResult,
  Invitation,
  InvitationStatus,
  InvitePreview,
  OrgRole,
} from '@omnirecord/contracts';
import type { Prisma } from '@omnirecord/db';
import { API_ENV, type ApiEnv } from '../config/env';
import { decryptSecret, encryptSecret, randomSecret, sha256Hex } from '../common/crypto';
import { ApiError, conflict, forbidden, notFound, unauthorized } from '../common/errors';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { toMember } from './member.dto';

export const INVITE_TTL_MS = 14 * 24 * 60 * 60 * 1000;

type InviteState = { acceptedAt: Date | null; revokedAt: Date | null; expiresAt: Date };

/** Pure: where an invite stands. Accepted and revoked win over expiry. */
export function inviteStatus(row: InviteState, now: Date): InvitationStatus {
  if (row.acceptedAt) return 'accepted';
  if (row.revokedAt) return 'revoked';
  if (row.expiresAt.getTime() <= now.getTime()) return 'expired';
  return 'pending';
}

/** Pure: why an invite can't be used, in words for the person holding the link; null if it can. */
export function inviteProblem(status: InvitationStatus): { code: string; message: string } | null {
  switch (status) {
    case 'pending':
      return null;
    case 'accepted':
      return {
        code: 'invite_used',
        message: 'This invite was already used. Sign in to open the organisation.',
      };
    case 'revoked':
      return { code: 'invite_revoked', message: 'This invite was cancelled. Ask for a new one.' };
    case 'expired':
      return { code: 'invite_expired', message: 'This invite has expired. Ask for a new one.' };
  }
}

const inviteNotFound = () =>
  new ApiError(404, 'invite_not_found', 'This invite link is not valid. Ask for a new one.');

/**
 * Invites by email. Someone who already has an account is added straight away. Anyone else gets a
 * link that works once: signing up (or signing in) with the invited email joins the org. The token
 * is stored as its SHA-256 for lookup and AES-GCM encrypted so admins can copy the link again.
 */
@Injectable()
export class InvitationsService {
  private readonly key: Buffer;

  constructor(
    private readonly prisma: PrismaService,
    private readonly live: LiveService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {
    this.key = Buffer.from(env.LINK_TOKEN_KEY, 'base64url');
  }

  async create(
    org: { orgId: string; role: OrgRole },
    inviterId: string,
    body: { email: string; role: OrgRole },
  ): Promise<CreateInvitationResult> {
    if (body.role === 'owner' && org.role !== 'owner')
      throw forbidden('Only an owner can invite another owner.');
    const user = await this.prisma.user.findUnique({ where: { email: body.email } });
    if (user?.disabledAt)
      throw conflict('account_disabled', 'This account is turned off, so it cannot be added.');
    if (user) {
      const exists = await this.prisma.membership.findUnique({
        where: { orgId_userId: { orgId: org.orgId, userId: user.id } },
      });
      if (exists) throw conflict('already_member', 'This person is already in the organisation.');
      const m = await this.prisma.$transaction(async (tx) => {
        await this.revokePending(tx, org.orgId, body.email);
        return tx.membership.create({
          data: { orgId: org.orgId, userId: user.id, role: body.role },
          include: { user: true },
        });
      });
      this.live.emitOrg(org.orgId, ['members']);
      return { status: 'added', member: toMember(m) };
    }
    const token = randomSecret(32);
    const now = new Date();
    const row = await this.prisma.$transaction(async (tx) => {
      // One live invite per email and org: a new one replaces the old link.
      await this.revokePending(tx, org.orgId, body.email);
      return tx.invitation.create({
        data: {
          orgId: org.orgId,
          email: body.email,
          role: body.role,
          tokenHash: sha256Hex(token),
          tokenEnc: encryptSecret(this.key, token),
          invitedById: inviterId,
          expiresAt: new Date(now.getTime() + INVITE_TTL_MS),
        },
        include: { invitedBy: { select: { displayName: true } } },
      });
    });
    this.live.emitOrg(org.orgId, ['members']);
    return { status: 'invited', invitation: this.toDto(row) };
  }

  /** Pending invites only: accepted, revoked and expired ones drop off the list. */
  async list(orgId: string): Promise<Invitation[]> {
    const rows = await this.prisma.invitation.findMany({
      where: { orgId, acceptedAt: null, revokedAt: null, expiresAt: { gt: new Date() } },
      include: { invitedBy: { select: { displayName: true } } },
      orderBy: { createdAt: 'desc' },
    });
    return rows.map((r) => this.toDto(r));
  }

  async revoke(orgId: string, id: string): Promise<void> {
    const row = await this.prisma.invitation.findFirst({ where: { id, orgId } });
    if (!row || inviteStatus(row, new Date()) !== 'pending') throw notFound('This invite');
    await this.prisma.invitation.update({ where: { id }, data: { revokedAt: new Date() } });
    this.live.emitOrg(orgId, ['members']);
  }

  async preview(token: string): Promise<InvitePreview> {
    const row = await this.prisma.invitation.findUnique({
      where: { tokenHash: sha256Hex(token) },
      include: {
        org: { select: { name: true } },
        invitedBy: { select: { displayName: true } },
      },
    });
    if (!row) throw inviteNotFound();
    const account = await this.prisma.user.findUnique({
      where: { email: row.email },
      select: { id: true },
    });
    return {
      orgId: row.orgId,
      orgName: row.org.name,
      email: row.email,
      role: row.role,
      invitedBy: row.invitedBy?.displayName ?? null,
      status: inviteStatus(row, new Date()),
      expiresAt: row.expiresAt.toISOString(),
      accountExists: !!account,
    };
  }

  /** A signed-in user accepts the invite for their own email. */
  async accept(token: string, userId: string) {
    const user = await this.prisma.user.findUnique({ where: { id: userId } });
    if (!user || user.disabledAt) throw unauthorized();
    const joined = await this.prisma.$transaction((tx) => this.acceptIn(tx, token, user));
    this.announceJoin(joined.orgId, user.displayName);
    return joined;
  }

  /**
   * Inside a transaction: checks the invite and the email, marks it used and adds the membership.
   * Sign-up calls this in the same transaction that creates the account, so a bad invite creates
   * nothing.
   */
  async acceptIn(
    tx: Prisma.TransactionClient,
    token: string,
    user: { id: string; email: string },
  ): Promise<{ orgId: string; orgName: string; role: OrgRole }> {
    const row = await tx.invitation.findUnique({
      where: { tokenHash: sha256Hex(token) },
      include: { org: { select: { name: true } } },
    });
    if (!row) throw inviteNotFound();
    const problem = inviteProblem(inviteStatus(row, new Date()));
    if (problem) throw new ApiError(410, problem.code, problem.message);
    if (row.email !== user.email)
      throw new ApiError(
        403,
        'invite_email_mismatch',
        'This invite is for a different email. Use the email it was sent to.',
      );
    // Conditional update: of two concurrent accepts with the same link, only one wins.
    const won = await tx.invitation.updateMany({
      where: { id: row.id, acceptedAt: null, revokedAt: null },
      data: { acceptedAt: new Date() },
    });
    if (won.count !== 1) {
      const used = inviteProblem('accepted')!;
      throw new ApiError(410, used.code, used.message);
    }
    const existing = await tx.membership.findUnique({
      where: { orgId_userId: { orgId: row.orgId, userId: user.id } },
    });
    if (!existing)
      await tx.membership.create({ data: { orgId: row.orgId, userId: user.id, role: row.role } });
    return { orgId: row.orgId, orgName: row.org.name, role: existing?.role ?? row.role };
  }

  /** After the transaction commits: other members' pages update and show who joined. */
  announceJoin(orgId: string, name: string): void {
    this.live.emitOrg(orgId, ['members'], { kind: 'member_joined', name });
  }

  private async revokePending(tx: Prisma.TransactionClient, orgId: string, email: string) {
    await tx.invitation.updateMany({
      where: { orgId, email, acceptedAt: null, revokedAt: null },
      data: { revokedAt: new Date() },
    });
  }

  private url(token: string): string {
    return `${this.env.PUBLIC_ADMIN_URL.replace(/\/+$/, '')}/invite/${token}`;
  }

  private toDto(row: {
    id: string;
    email: string;
    role: OrgRole;
    createdAt: Date;
    expiresAt: Date;
    tokenEnc: string;
    invitedBy: { displayName: string } | null;
  }): Invitation {
    return {
      id: row.id,
      email: row.email,
      role: row.role,
      invitedBy: row.invitedBy?.displayName ?? null,
      createdAt: row.createdAt.toISOString(),
      expiresAt: row.expiresAt.toISOString(),
      url: this.url(decryptSecret(this.key, row.tokenEnc)),
    };
  }
}
