import { Controller, Delete, Get, HttpCode, Inject, Param, Post, Req } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import {
  AcceptInviteResultSchema,
  CreateInvitationBodySchema,
  CreateInvitationResultSchema,
  InvitationListSchema,
  InviteTokenSchema,
  InvitePreviewSchema,
  type OrgRole,
} from '@omnirecord/contracts';
import type { FastifyRequest } from 'fastify';
import type { z } from 'zod';
import { CurrentOrg, CurrentUser, MinRole, Staff, StaffOrg } from '../auth/guards';
import { API_ENV, type ApiEnv } from '../config/env';
import { hashIp } from '../common/crypto';
import { ApiError } from '../common/errors';
import { RATE_RULES, RateLimitService } from '../common/rate-limit';
import { ApiZodBody, ApiZodResponse, IdParam, ZBody } from '../common/zod';
import { InvitationsService } from './invitations.service';

/** A malformed token can't match an invite, so it gets the same answer as an unknown one. */
function inviteToken(raw: string): string {
  if (!InviteTokenSchema.safeParse(raw).success)
    throw new ApiError(
      404,
      'invite_not_found',
      'This invite link is not valid. Ask for a new one.',
    );
  return raw;
}

@ApiTags('invitations')
@Controller()
export class InvitationsController {
  constructor(
    private readonly invites: InvitationsService,
    private readonly limits: RateLimitService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {}

  @Get('orgs/:orgId/invitations')
  @StaffOrg()
  @MinRole('admin')
  @ApiZodResponse(InvitationListSchema)
  async list(@CurrentOrg() org: { orgId: string }) {
    return { items: await this.invites.list(org.orgId) };
  }

  @Post('orgs/:orgId/invitations')
  @StaffOrg()
  @MinRole('admin')
  @ApiZodBody(CreateInvitationBodySchema)
  @ApiZodResponse(CreateInvitationResultSchema, 201)
  create(
    @CurrentOrg() org: { orgId: string; role: OrgRole },
    @CurrentUser() user: { id: string },
    @ZBody(CreateInvitationBodySchema) body: z.output<typeof CreateInvitationBodySchema>,
  ) {
    return this.invites.create(org, user.id, body);
  }

  @Delete('orgs/:orgId/invitations/:invitationId')
  @StaffOrg()
  @MinRole('admin')
  @HttpCode(204)
  async revoke(@CurrentOrg() org: { orgId: string }, @IdParam('invitationId') id: string) {
    await this.invites.revoke(org.orgId, id);
  }

  /** Public: the person holding the link sees which org and email it is for. */
  @Get('invitations/:token')
  @ApiZodResponse(InvitePreviewSchema)
  preview(@Param('token') raw: string, @Req() req: FastifyRequest) {
    this.limit(req);
    return this.invites.preview(inviteToken(raw));
  }

  @Post('invitations/:token/accept')
  @HttpCode(200)
  @Staff()
  @ApiZodResponse(AcceptInviteResultSchema)
  accept(
    @Param('token') raw: string,
    @CurrentUser() user: { id: string },
    @Req() req: FastifyRequest,
  ) {
    this.limit(req);
    return this.invites.accept(inviteToken(raw), user.id);
  }

  private limit(req: FastifyRequest) {
    this.limits.consume(
      `invite:ip:${hashIp(this.env.IP_HASH_SALT, req.ip)}`,
      RATE_RULES.invitePerIp,
    );
  }
}
