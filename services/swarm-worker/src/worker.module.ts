import { Module } from '@nestjs/common';
import { LoggerModule } from 'nestjs-pino';
import { WORKER_ENV, type WorkerEnv } from './config/env';
import { EnvModule } from './config/env.module';
import { SwarmConsumersService } from './jobs/swarm-consumers.service';
import { LlmRegistry } from './llm/registry';
import { PrismaService } from './prisma.service';

@Module({
  imports: [
    EnvModule,
    LoggerModule.forRootAsync({
      inject: [WORKER_ENV],
      useFactory: (env: WorkerEnv) => ({
        pinoHttp: { level: env.LOG_LEVEL, base: { service: 'swarm-worker' } },
      }),
    }),
  ],
  providers: [
    PrismaService,
    {
      provide: LlmRegistry,
      inject: [WORKER_ENV],
      useFactory: (env: WorkerEnv) => LlmRegistry.fromEnv(env),
    },
    SwarmConsumersService,
  ],
})
export class WorkerModule {}
