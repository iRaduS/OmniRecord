import { Controller, Get, Req, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { CurrentOrg, StaffOrg } from '../auth/guards';
import { LiveService } from './live.service';
import { openSse } from './sse';

/**
 * One stream per dashboard tab for the whole org: `event: change` with `{ eventId?, topics,
 * notice? }` whenever an event's clips, jobs, personas, links or counts change, or the members
 * do. The dashboard reads it with fetch (so the Bearer token goes in a header), refetches the
 * matching queries and shows a toast for notices.
 */
@ApiTags('live')
@Controller('orgs/:orgId')
@StaffOrg()
export class LiveController {
  constructor(private readonly live: LiveService) {}

  @Get('live')
  stream(
    @CurrentOrg() org: { orgId: string },
    @Req() req: FastifyRequest,
    @Res() reply: FastifyReply,
  ): void {
    let unsubscribe = () => {};
    const send = openSse(req, reply, () => unsubscribe());
    unsubscribe = this.live.subscribeOrg(org.orgId, (change) => send('change', change));
  }
}
