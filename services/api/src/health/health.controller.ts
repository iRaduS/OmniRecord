import { Controller, Get, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import type { FastifyReply } from 'fastify';
import { PrismaService } from '../prisma/prisma.service';
import { QueueService } from '../queue/queue.service';
import { StorageService } from '../storage/storage.service';

type Check = 'ok' | 'error' | 'not_configured';

@ApiTags('health')
@Controller('health')
export class HealthController {
  constructor(
    private readonly prisma: PrismaService,
    private readonly queue: QueueService,
    private readonly storage: StorageService,
  ) {}

  /** Liveness: the process is up. */
  @Get()
  live() {
    return { status: 'ok' };
  }

  /** Readiness: Postgres and RabbitMQ reachable; S3 may be not_configured during setup. */
  @Get('ready')
  async ready(@Res({ passthrough: true }) reply: FastifyReply) {
    const [database, queue, storage] = await Promise.all([
      this.prisma.$queryRaw`SELECT 1`.then(
        (): Check => 'ok',
        (): Check => 'error',
      ),
      Promise.resolve<Check>(this.queue.client.isConnected() ? 'ok' : 'error'),
      this.storage.check(),
    ]);
    const ready = database === 'ok' && queue === 'ok' && storage !== 'error';
    reply.status(ready ? 200 : 503);
    return { status: ready ? 'ready' : 'not_ready', checks: { database, queue, storage } };
  }
}
