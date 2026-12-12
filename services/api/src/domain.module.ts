import { Global, Module } from '@nestjs/common';
import { APP_FILTER } from '@nestjs/core';
import { AuthController } from './auth/auth.controller';
import { AuthService } from './auth/auth.service';
import { ApiErrorFilter } from './common/error.filter';
import { RateLimitService } from './common/rate-limit';
import { OrgsController } from './orgs/orgs.controller';

/** M1 + M2: auth, orgs, events, uploads, links, personas trigger, jobs and the fan endpoints. */
@Global()
@Module({
  controllers: [AuthController, OrgsController],
  providers: [{ provide: APP_FILTER, useClass: ApiErrorFilter }, RateLimitService, AuthService],
  exports: [RateLimitService],
})
export class DomainModule {}
