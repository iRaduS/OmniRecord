import { Module } from '@nestjs/common';
import type { IncomingMessage } from 'node:http';
import { LoggerModule } from 'nestjs-pino';
import { API_ENV, type ApiEnv } from './config/env';
import { EnvModule } from './config/env.module';
import { DomainModule } from './domain.module';
import { HealthModule } from './health/health.module';
import { PrismaModule } from './prisma/prisma.module';
import { QueueModule } from './queue/queue.module';
import { StorageModule } from './storage/storage.module';

/** Link tokens are capabilities: never in a log line, not even in a URL. */
export const redactUrl = (url: string | undefined) =>
  (url ?? '').replace(/(\/public\/links\/)[^/?#]+/, '$1[redacted]');

@Module({
  imports: [
    EnvModule,
    LoggerModule.forRootAsync({
      inject: [API_ENV],
      useFactory: (env: ApiEnv) => ({
        pinoHttp: {
          level: env.LOG_LEVEL,
          base: { service: 'api' },
          // Never log credentials, tokens or fan PII (CLAUDE.md ground rules).
          redact: [
            'req.headers.authorization',
            'req.headers.cookie',
            'req.headers["x-submission-token"]',
            'res.headers["set-cookie"]',
          ],
          serializers: {
            req: (req: IncomingMessage & { id?: unknown }) => ({
              id: req.id,
              method: req.method,
              url: redactUrl(req.url),
            }),
          },
        },
      }),
    }),
    PrismaModule,
    QueueModule,
    StorageModule,
    HealthModule,
    DomainModule,
  ],
})
export class AppModule {}
