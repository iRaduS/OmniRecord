import { Module } from '@nestjs/common';
import { LoggerModule } from 'nestjs-pino';
import { WORKER_ENV, type WorkerEnv } from './config/env';
import { EnvModule } from './config/env.module';
import { SwarmConsumersService } from './jobs/swarm-consumers.service';
import { SwarmJobs } from './jobs/swarm-jobs.service';
import { LlmRegistry } from './llm/registry';
import { PrismaService } from './prisma.service';
import { StorageReader } from './storage';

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
    StorageReader,
    SwarmJobs,
    SwarmConsumersService,
  ],
})
export class WorkerModule {}
