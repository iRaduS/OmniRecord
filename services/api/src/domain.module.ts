import { Global, Module } from '@nestjs/common';
import { APP_FILTER } from '@nestjs/core';
import { AuthController } from './auth/auth.controller';
import { AuthService } from './auth/auth.service';
import { ClipsService } from './clips/clips.service';
import { ApiErrorFilter } from './common/error.filter';
import { RateLimitService } from './common/rate-limit';
import { EventsService } from './events/events.service';
import { StaffController } from './events/staff.controller';
import { JobsService } from './jobs/jobs.service';
import { OrchestratorConsumer } from './jobs/orchestrator.consumer';
import { LinksService } from './links/links.service';
import { LiveController } from './live/live.controller';
import { LiveService } from './live/live.service';
import { TrackService } from './media/track.service';
import { InvitationsController } from './orgs/invitations.controller';
import { InvitationsService } from './orgs/invitations.service';
import { OrgsController } from './orgs/orgs.controller';
import { PersonasService } from './personas/personas.service';
import { PublicController } from './public/public.controller';
import { SubmissionsService } from './public/submissions.service';
import { ProbeResultsService } from './results/probe.service';

/** M1 + M2: auth, orgs, invites, events, uploads, links, personas trigger, jobs and the fan endpoints. */
@Global()
@Module({
  controllers: [
    AuthController,
    OrgsController,
    InvitationsController,
    StaffController,
    PublicController,
    LiveController,
  ],
  providers: [
    { provide: APP_FILTER, useClass: ApiErrorFilter },
    RateLimitService,
    LiveService,
    AuthService,
    InvitationsService,
    EventsService,
    TrackService,
    LinksService,
    ClipsService,
    PersonasService,
    JobsService,
    ProbeResultsService,
    OrchestratorConsumer,
    SubmissionsService,
  ],
  exports: [JobsService, RateLimitService],
})
export class DomainModule {}
