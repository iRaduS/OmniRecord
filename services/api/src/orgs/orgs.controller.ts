import { Controller, Delete, Get, HttpCode, Patch, Post } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import {
  AddMemberBodySchema,
  CreateOrgBodySchema,
  MemberListSchema,
  MemberSchema,
  OrgListSchema,
  OrgSchema,
  PatchMemberBodySchema,
  type OrgRole,
} from '@omnirecord/contracts';
import { randomBytes } from 'node:crypto';
import type { z } from 'zod';
import { CurrentOrg, CurrentUser, MinRole, Staff, StaffOrg } from '../auth/guards';
import { ApiError, conflict, forbidden, notFound } from '../common/errors';
import { ApiZodBody, ApiZodResponse, IdParam, ZBody } from '../common/zod';
import { PrismaService } from '../prisma/prisma.service';

type Org = { orgId: string; role: OrgRole };

export function slugify(name: string): string {
  const base = name
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40);
  return base || 'org';
}

@ApiTags('orgs')
@Controller('orgs')
export class OrgsController {
  constructor(private readonly prisma: PrismaService) {}

  @Post()
  @Staff()
  @ApiZodBody(CreateOrgBodySchema)
  @ApiZodResponse(OrgSchema, 201)
  async create(
    @CurrentUser() user: { id: string },
    @ZBody(CreateOrgBodySchema) body: z.output<typeof CreateOrgBodySchema>,
  ) {
    let slug = slugify(body.name);
    if (await this.prisma.organization.findUnique({ where: { slug } }))
      slug = `${slug}-${randomBytes(3).toString('hex')}`;
    const org = await this.prisma.organization.create({
      data: {
        name: body.name,
        slug,
        kind: body.kind,
        memberships: { create: { userId: user.id, role: 'owner' } },
      },
    });
    return { id: org.id, name: org.name, slug: org.slug, kind: org.kind, role: 'owner' as const };
  }

  @Get()
  @Staff()
  @ApiZodResponse(OrgListSchema)
  async list(@CurrentUser() user: { id: string }) {
    const memberships = await this.prisma.membership.findMany({
      where: { userId: user.id },
      include: { org: true },
      orderBy: { createdAt: 'asc' },
    });
    return {
      items: memberships.map((m) => ({
        id: m.org.id,
        name: m.org.name,
        slug: m.org.slug,
        kind: m.org.kind,
        role: m.role,
      })),
    };
  }

  @Get(':orgId/members')
  @StaffOrg()
  @ApiZodResponse(MemberListSchema)
  async members(@CurrentOrg() org: Org) {
    const rows = await this.prisma.membership.findMany({
      where: { orgId: org.orgId },
      include: { user: true },
      orderBy: { createdAt: 'asc' },
    });
    return { items: rows.map(toMember) };
  }

  @Post(':orgId/members')
  @StaffOrg()
  @MinRole('admin')
  @ApiZodBody(AddMemberBodySchema)
  @ApiZodResponse(MemberSchema, 201)
  async addMember(
    @CurrentOrg() org: Org,
    @ZBody(AddMemberBodySchema) body: z.output<typeof AddMemberBodySchema>,
  ) {
    if (body.role === 'owner' && org.role !== 'owner')
      throw forbidden('Only an owner can add another owner.');
    const user = await this.prisma.user.findUnique({ where: { email: body.email } });
    if (!user || user.disabledAt)
      throw new ApiError(
        404,
        'user_not_found',
        'No account with this email. Ask them to sign up first.',
      );
    const exists = await this.prisma.membership.findUnique({
      where: { orgId_userId: { orgId: org.orgId, userId: user.id } },
    });
    if (exists) throw conflict('already_member', 'This person is already in the organisation.');
    const m = await this.prisma.membership.create({
      data: { orgId: org.orgId, userId: user.id, role: body.role },
      include: { user: true },
    });
    return toMember(m);
  }

  @Patch(':orgId/members/:userId')
  @StaffOrg()
  @MinRole('owner')
  @ApiZodBody(PatchMemberBodySchema)
  @ApiZodResponse(MemberSchema)
  async patchMember(
    @CurrentOrg() org: Org,
    @IdParam('userId') userId: string,
    @ZBody(PatchMemberBodySchema) body: z.output<typeof PatchMemberBodySchema>,
  ) {
    const m = await this.findMember(org.orgId, userId);
    if (m.role === 'owner' && body.role !== 'owner') await this.keepAnOwner(org.orgId);
    const updated = await this.prisma.membership.update({
      where: { id: m.id },
      data: { role: body.role },
      include: { user: true },
    });
    return toMember(updated);
  }

  @Delete(':orgId/members/:userId')
  @StaffOrg()
  @MinRole('owner')
  @HttpCode(204)
  async removeMember(@CurrentOrg() org: Org, @IdParam('userId') userId: string) {
    const m = await this.findMember(org.orgId, userId);
    if (m.role === 'owner') await this.keepAnOwner(org.orgId);
    await this.prisma.membership.delete({ where: { id: m.id } });
  }

  private async findMember(orgId: string, userId: string) {
    const m = await this.prisma.membership.findUnique({
      where: { orgId_userId: { orgId, userId } },
    });
    if (!m) throw notFound('This member');
    return m;
  }

  private async keepAnOwner(orgId: string) {
    const owners = await this.prisma.membership.count({ where: { orgId, role: 'owner' } });
    if (owners <= 1)
      throw conflict('last_owner', 'An organisation needs at least one owner. Add another first.');
  }
}

function toMember(m: {
  userId: string;
  role: OrgRole;
  createdAt: Date;
  user: { email: string; displayName: string };
}) {
  return {
    userId: m.userId,
    email: m.user.email,
    displayName: m.user.displayName,
    role: m.role,
    joinedAt: m.createdAt.toISOString(),
  };
}
