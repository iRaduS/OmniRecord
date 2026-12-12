import { Controller, Get, Req, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { CurrentOrg, StaffOrg } from '../auth/guards';
import { IdParam } from '../common/zod';
import { EventsService } from '../events/events.service';
import { LiveService, type LiveTopic } from './live.service';

const PING_MS = 20_000;

/**
 * Server-sent events for one event: `event: change` with `{ topics }` whenever its clips, jobs,
 * personas, links or counts change. The dashboard reads it with fetch (so the Bearer token goes
 * in a header) and refetches the matching queries; nothing but topic names travels on it.
 */
@ApiTags('live')
@Controller('orgs/:orgId/events/:eventId')
@StaffOrg()
export class LiveController {
  constructor(
    private readonly live: LiveService,
    private readonly events: EventsService,
  ) {}

  @Get('live')
  async stream(
    @CurrentOrg() org: { orgId: string },
    @IdParam('eventId') eventId: string,
    @Req() req: FastifyRequest,
    @Res() reply: FastifyReply,
  ): Promise<void> {
    await this.events.find(org.orgId, eventId); // 404 for another org's event, before streaming
    reply.hijack();
    const raw = reply.raw;
    raw.writeHead(200, {
      ...(reply.getHeaders() as Record<string, string>), // CORS headers set by the plugin
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-store',
      connection: 'keep-alive',
      'x-accel-buffering': 'no',
    });
    const send = (event: string, data: unknown) =>
      raw.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    raw.write('retry: 3000\n\n');
    send('ready', {});
    const unsubscribe = this.live.subscribe(org.orgId, eventId, (topics: LiveTopic[]) =>
      send('change', { topics }),
    );
    const ping = setInterval(() => raw.write(': ping\n\n'), PING_MS);
    ping.unref();
    req.raw.on('close', () => {
      clearInterval(ping);
      unsubscribe();
    });
  }
}
