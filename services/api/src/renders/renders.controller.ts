import { Controller, Get, HttpCode, Post } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import {
  CandidatesResponseSchema,
  ClipMediaSchema,
  CreatedRenderSchema,
  CreditsSchema,
  RenderListSchema,
  RenderProgressSchema,
  RetryRenderBodySchema,
  SelectBodySchema,
  SelectionSchema,
} from '@omnirecord/contracts';
import type { z } from 'zod';
import { CurrentOrg, CurrentUser, MinRole, StaffOrg } from '../auth/guards';
import { ApiZodBody, ApiZodResponse, IdParam, ZBody } from '../common/zod';
import { SwarmService } from '../swarm/swarm.service';
import { RendersService } from './renders.service';

type Org = { orgId: string };
type User = { id: string };

/** Generate, render progress, retry, the Swarm, results and the pick (docs/API.md, M3–M4). */
@ApiTags('renders')
@Controller('orgs/:orgId')
@StaffOrg()
export class RendersController {
  constructor(
    private readonly renders: RendersService,
    private readonly swarm: SwarmService,
  ) {}

  @Post('events/:eventId/renders')
  @MinRole('admin')
  @ApiZodResponse(CreatedRenderSchema, 201)
  generate(@CurrentOrg() org: Org, @CurrentUser() user: User, @IdParam('eventId') eventId: string) {
    return this.renders.generate(org.orgId, eventId, user.id);
  }

  @Get('events/:eventId/renders')
  @ApiZodResponse(RenderListSchema)
  list(@CurrentOrg() org: Org, @IdParam('eventId') eventId: string) {
    return this.renders.list(org.orgId, eventId);
  }

  @Get('renders/:renderId')
  @ApiZodResponse(RenderProgressSchema)
  progress(@CurrentOrg() org: Org, @IdParam('renderId') renderId: string) {
    return this.renders.progress(org.orgId, renderId);
  }

  @Post('renders/:renderId/retry')
  @HttpCode(200)
  @MinRole('admin')
  @ApiZodBody(RetryRenderBodySchema)
  @ApiZodResponse(RenderProgressSchema)
  async retry(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('renderId') renderId: string,
    @ZBody(RetryRenderBodySchema.optional())
    body: z.output<typeof RetryRenderBodySchema> | undefined,
  ) {
    const cell = body?.cell;
    const swarm = await this.swarm.hasFailedVerdicts(org.orgId, renderId);
    if (!cell && !swarm) return this.renders.retry(org.orgId, renderId, user.id);
    const [personaKey, candidateId] = cell ? cell.split(':') : [];
    await this.swarm.retryFailed(
      org.orgId,
      renderId,
      cell ? { personaKey, candidateId } : undefined,
    );
    return this.renders.progress(org.orgId, renderId);
  }

  /** Run the Swarm on a render's candidates now (again: replaces the previous scores). */
  @Post('renders/:renderId/swarm')
  @HttpCode(200)
  @MinRole('admin')
  @ApiZodResponse(RenderProgressSchema)
  async startSwarm(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('renderId') renderId: string,
  ) {
    await this.swarm.start(renderId, { orgId: org.orgId, userId: user.id, mode: 'manual' });
    return this.renders.progress(org.orgId, renderId);
  }

  @Get('renders/:renderId/candidates')
  @ApiZodResponse(CandidatesResponseSchema)
  candidates(@CurrentOrg() org: Org, @IdParam('renderId') renderId: string) {
    return this.swarm.results(org.orgId, renderId);
  }

  @Get('candidates/:candidateId/credits')
  @ApiZodResponse(CreditsSchema)
  credits(@CurrentOrg() org: Org, @IdParam('candidateId') candidateId: string) {
    return this.swarm.credits(org.orgId, candidateId);
  }

  @Post('events/:eventId/selection')
  @HttpCode(200)
  @MinRole('admin')
  @ApiZodBody(SelectBodySchema)
  @ApiZodResponse(SelectionSchema)
  select(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('eventId') eventId: string,
    @ZBody(SelectBodySchema) { candidateId }: z.output<typeof SelectBodySchema>,
  ) {
    return this.swarm.select(org.orgId, eventId, candidateId, user.id);
  }

  @Get('candidates/:candidateId/media')
  @ApiZodResponse(ClipMediaSchema)
  candidateMedia(@CurrentOrg() org: Org, @IdParam('candidateId') candidateId: string) {
    return this.renders.candidateMedia(org.orgId, candidateId);
  }
}
