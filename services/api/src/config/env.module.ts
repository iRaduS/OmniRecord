import { Global, Module } from '@nestjs/common';
import { API_ENV, parseApiEnv } from './env';

@Global()
@Module({
  providers: [{ provide: API_ENV, useFactory: () => parseApiEnv() }],
  exports: [API_ENV],
})
export class EnvModule {}
