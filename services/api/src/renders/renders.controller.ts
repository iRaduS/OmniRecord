import { Controller, Get, HttpCode, Post } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import {
  ClipMediaSchema,
  CreatedRenderSchema,
  RenderListSchema,
  RenderProgressSchema,
} from '@omnirecord/contracts';
import { CurrentOrg, CurrentUser, MinRole, StaffOrg } from '../auth/guards';
import { ApiZodResponse, IdParam } from '../common/zod';
import { RendersService } from './renders.service';

type Org = { orgId: string };
type User = { id: string };

/** Generate, render progress, retry and candidate playback (docs/API.md, M3). */
@ApiTags('renders')
@Controller('orgs/:orgId')
@StaffOrg()
export class RendersController {
  constructor(private readonly renders: RendersService) {}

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
  @ApiZodResponse(RenderProgressSchema)
  retry(@CurrentOrg() org: Org, @CurrentUser() user: User, @IdParam('renderId') renderId: string) {
    return this.renders.retry(org.orgId, renderId, user.id);
  }

  @Get('candidates/:candidateId/media')
  @ApiZodResponse(ClipMediaSchema)
  candidateMedia(@CurrentOrg() org: Org, @IdParam('candidateId') candidateId: string) {
    return this.renders.candidateMedia(org.orgId, candidateId);
  }
}
