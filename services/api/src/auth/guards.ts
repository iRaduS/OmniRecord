import {
  type CanActivate,
  type ExecutionContext,
  Inject,
  Injectable,
  SetMetadata,
  UseGuards,
  applyDecorators,
  createParamDecorator,
} from '@nestjs/common';
import { Reflector } from '@nestjs/core';
import { ApiBearerAuth } from '@nestjs/swagger';
import type { OrgRole } from '@omnirecord/contracts';
import type { FastifyRequest } from 'fastify';
import { API_ENV, type ApiEnv } from '../config/env';
import { forbidden, notFound, unauthorized } from '../common/errors';
import { isUuid } from '../common/zod';
import { PrismaService } from '../prisma/prisma.service';
import { verifyAccessToken } from './tokens';

declare module 'fastify' {
  interface FastifyRequest {
    user?: { id: string };
    org?: { orgId: string; role: OrgRole };
  }
}

/** Staff routes: a valid Bearer access token. Sets `request.user`. */
@Injectable()
export class JwtGuard implements CanActivate {
  constructor(@Inject(API_ENV) private readonly env: ApiEnv) {}

  canActivate(ctx: ExecutionContext): boolean {
    const req = ctx.switchToHttp().getRequest<FastifyRequest>();
    const header = req.headers.authorization;
    if (!header?.startsWith('Bearer ')) throw unauthorized();
    const claims = verifyAccessToken(
      this.env.JWT_SECRET,
      header.slice(7).trim(),
      Math.floor(Date.now() / 1000),
    );
    if (!claims || !isUuid(claims.sub)) throw unauthorized('Your session ended. Sign in again.');
    req.user = { id: claims.sub };
    return true;
  }
}

const ROLE_KEY = 'omni:min-role';
const RANK: Record<OrgRole, number> = { member: 0, admin: 1, owner: 2 };
export const roleAtLeast = (role: OrgRole, needed: OrgRole) => RANK[role] >= RANK[needed];

/** Minimum org role for a route (default: member). */
export const MinRole = (role: OrgRole) => SetMetadata(ROLE_KEY, role);

/**
 * Org-scoped routes: resolves `orgId` from the route and the caller's membership. Not a member (or
 * not a UUID) is a 404, so other tenants' orgs are indistinguishable from missing ones. Services
 * then filter every query by `request.org.orgId`.
 */
@Injectable()
export class OrgGuard implements CanActivate {
  constructor(
    private readonly prisma: PrismaService,
    private readonly reflector: Reflector,
  ) {}

  async canActivate(ctx: ExecutionContext): Promise<boolean> {
    const req = ctx.switchToHttp().getRequest<FastifyRequest>();
    if (!req.user) throw unauthorized();
    const orgId = (req.params as Record<string, string | undefined>).orgId;
    if (!isUuid(orgId)) throw notFound('This organisation');
    const membership = await this.prisma.membership.findUnique({
      where: { orgId_userId: { orgId, userId: req.user.id } },
      select: { role: true, user: { select: { disabledAt: true } } },
    });
    if (!membership) throw notFound('This organisation');
    if (membership.user.disabledAt) throw unauthorized('This account is disabled.');
    const needed =
      this.reflector.getAllAndOverride<OrgRole | undefined>(ROLE_KEY, [
        ctx.getHandler(),
        ctx.getClass(),
      ]) ?? 'member';
    if (!roleAtLeast(membership.role, needed))
      throw forbidden(`This needs the ${needed} role in this organisation.`);
    req.org = { orgId: orgId.toLowerCase(), role: membership.role };
    return true;
  }
}

/** Every staff route: signed in. */
export const Staff = () => applyDecorators(UseGuards(JwtGuard), ApiBearerAuth());
/** Every org-scoped staff route: signed in and a member of `:orgId`. */
export const StaffOrg = () => applyDecorators(UseGuards(JwtGuard, OrgGuard), ApiBearerAuth());

export const CurrentUser = createParamDecorator((_: unknown, ctx: ExecutionContext) => {
  const user = ctx.switchToHttp().getRequest<FastifyRequest>().user;
  if (!user) throw unauthorized();
  return user;
});

export const CurrentOrg = createParamDecorator((_: unknown, ctx: ExecutionContext) => {
  const org = ctx.switchToHttp().getRequest<FastifyRequest>().org;
  if (!org) throw unauthorized();
  return org;
});
