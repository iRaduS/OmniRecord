import { Controller, Get, Headers, HttpCode, Inject, Param, Post, Req, Res } from '@nestjs/common';
import { ApiHeader, ApiTags } from '@nestjs/swagger';
import {
  CompleteSubmissionBodySchema,
  CreateSubmissionBodySchema,
  CreatedSubmissionSchema,
  LinkInfoSchema,
  RetryClipBodySchema,
  RetryClipSchema,
  SubmissionStatusSchema,
  type CreateSubmissionBody,
} from '@omnirecord/contracts';
import type { FastifyReply, FastifyRequest } from 'fastify';
import type { z } from 'zod';
import { API_ENV, type ApiEnv } from '../config/env';
import { hashIp, sha256Hex } from '../common/crypto';
import { RATE_RULES, RateLimitService } from '../common/rate-limit';
import { ApiZodBody, ApiZodResponse, ZBody } from '../common/zod';
import { LiveService } from '../live/live.service';
import { openSse } from '../live/sse';
import { SubmissionsService, type FanMeta } from './submissions.service';

const TOKEN_HEADER = 'x-submission-token';

/** Fan upload endpoints (no account): the link token, then the submission token. Rate-limited. */
@ApiTags('public')
@Controller('public')
export class PublicController {
  constructor(
    private readonly submissions: SubmissionsService,
    private readonly limits: RateLimitService,
    private readonly live: LiveService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {}

  @Get('links/:token')
  @ApiZodResponse(LinkInfoSchema)
  card(@Param('token') token: string, @Req() req: FastifyRequest) {
    const meta = this.meta(req);
    this.limits.consume(`card:ip:${meta.ipHash}`, RATE_RULES.linkCardPerIp);
    return this.submissions.linkCard(token);
  }

  @Post('links/:token/submissions')
  @ApiZodBody(CreateSubmissionBodySchema)
  @ApiZodResponse(CreatedSubmissionSchema, 201)
  create(
    @Param('token') token: string,
    @ZBody(CreateSubmissionBodySchema) body: CreateSubmissionBody,
    @Req() req: FastifyRequest,
  ) {
    const meta = this.meta(req);
    this.limits.consume(`submit:ip:${meta.ipHash}`, RATE_RULES.submissionPerIp);
    this.limits.consume(`submit:link:${sha256Hex(token)}`, RATE_RULES.submissionPerLink);
    return this.submissions.create(token, body, meta);
  }

  @Post('submissions/:id/complete')
  @HttpCode(200)
  @ApiHeader({ name: TOKEN_HEADER, required: true })
  @ApiZodBody(CompleteSubmissionBodySchema)
  @ApiZodResponse(SubmissionStatusSchema)
  complete(
    @Param('id') id: string,
    @Headers(TOKEN_HEADER) token: string | undefined,
    @ZBody(CompleteSubmissionBodySchema) body: z.output<typeof CompleteSubmissionBodySchema>,
    @Req() req: FastifyRequest,
  ) {
    this.limitCalls(req);
    return this.submissions.complete(id, token, body.uploadedClipIds);
  }

  @Post('submissions/:id/clips/:clipId/retry')
  @HttpCode(200)
  @ApiHeader({ name: TOKEN_HEADER, required: true })
  @ApiZodBody(RetryClipBodySchema)
  @ApiZodResponse(RetryClipSchema)
  retry(
    @Param('id') id: string,
    @Param('clipId') clipId: string,
    @Headers(TOKEN_HEADER) token: string | undefined,
    @ZBody(RetryClipBodySchema) body: z.output<typeof RetryClipBodySchema>,
    @Req() req: FastifyRequest,
  ) {
    this.limitCalls(req);
    return this.submissions.retry(id, token, clipId, body);
  }

  @Get('submissions/:id')
  @ApiHeader({ name: TOKEN_HEADER, required: true })
  @ApiZodResponse(SubmissionStatusSchema)
  status(
    @Param('id') id: string,
    @Headers(TOKEN_HEADER) token: string | undefined,
    @Req() req: FastifyRequest,
  ) {
    this.limitCalls(req);
    return this.submissions.status(id, token);
  }

  /**
   * Server-sent events for the fan's own submission: `event: change` whenever one of its clips
   * arrives, is checked or needs re-sending. The page then reads the status above.
   */
  @Get('submissions/:id/live')
  @ApiHeader({ name: TOKEN_HEADER, required: true })
  async liveStatus(
    @Param('id') id: string,
    @Headers(TOKEN_HEADER) token: string | undefined,
    @Req() req: FastifyRequest,
    @Res() reply: FastifyReply,
  ): Promise<void> {
    this.limitCalls(req);
    await this.submissions.status(id, token); // 401/410 before streaming
    let unsubscribe = () => {};
    const send = openSse(req, reply, () => unsubscribe());
    unsubscribe = this.live.subscribeSubmission(id, () => send('change', {}));
  }

  private limitCalls(req: FastifyRequest) {
    this.limits.consume(`subcall:ip:${this.meta(req).ipHash}`, RATE_RULES.submissionCallsPerIp);
  }

  private meta(req: FastifyRequest): FanMeta {
    const ua = req.headers['user-agent'];
    return {
      ipHash: hashIp(this.env.IP_HASH_SALT, req.ip),
      userAgent: typeof ua === 'string' ? ua : null,
    };
  }
}
