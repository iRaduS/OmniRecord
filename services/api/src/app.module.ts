import { Module } from '@nestjs/common';
import { LoggerModule } from 'nestjs-pino';
import { API_ENV, type ApiEnv } from './config/env';
import { EnvModule } from './config/env.module';
import { HealthModule } from './health/health.module';
import { PrismaModule } from './prisma/prisma.module';
import { QueueModule } from './queue/queue.module';
import { StorageModule } from './storage/storage.module';

@Module({
  imports: [
    EnvModule,
    LoggerModule.forRootAsync({
      inject: [API_ENV],
      useFactory: (env: ApiEnv) => ({
        pinoHttp: {
          level: env.LOG_LEVEL,
          base: { service: 'api' },
          // Never log credentials or tokens (CLAUDE.md ground rules).
          redact: ['req.headers.authorization', 'req.headers.cookie', 'res.headers["set-cookie"]'],
        },
      }),
    }),
    PrismaModule,
    QueueModule,
    StorageModule,
    HealthModule,
  ],
})
export class AppModule {}
