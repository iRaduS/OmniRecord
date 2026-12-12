import { Global, Module } from '@nestjs/common';
import { WORKER_ENV, parseWorkerEnv } from './env';

@Global()
@Module({
  providers: [{ provide: WORKER_ENV, useFactory: () => parseWorkerEnv() }],
  exports: [WORKER_ENV],
})
export class EnvModule {}
