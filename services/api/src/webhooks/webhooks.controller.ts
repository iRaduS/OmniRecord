import {
  Controller,
  Headers,
  HttpCode,
  Inject,
  Post,
  type RawBodyRequest,
  Req,
} from '@nestjs/common';
import { ApiExcludeController } from '@nestjs/swagger';
import { OmniMixWebhookSchema } from '@omnirecord/contracts';
import type { FastifyRequest } from 'fastify';
import { ApiError, unauthorized } from '../common/errors';
import { parseOrThrow } from '../common/zod';
import { API_ENV, type ApiEnv } from '../config/env';
import { RendersService } from '../renders/renders.service';
import { verifySignature } from './signature';

/** Webhooks from counterparts (docs/contracts/README.md): HMAC-signed, deduplicated by event id. */
@ApiExcludeController()
@Controller('webhooks')
export class WebhooksController {
  constructor(
    private readonly renders: RendersService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {}

  @Post('omnimix')
  @HttpCode(204)
  async omnimix(
    @Req() req: RawBodyRequest<FastifyRequest>,
    @Headers('x-omnirecord-signature') signature: string | undefined,
    @Headers('x-omnirecord-event-id') eventId: string | undefined,
  ): Promise<void> {
    const raw = req.rawBody;
    const now = Math.floor(Date.now() / 1000);
    if (!raw || !verifySignature(this.env.OMNIMIX_WEBHOOK_SECRET, raw, signature, now))
      throw unauthorized('Missing, wrong or expired webhook signature.');
    let body: unknown;
    try {
      body = JSON.parse(raw.toString('utf8'));
    } catch {
      throw new ApiError(400, 'invalid_request', 'The body is not valid JSON.');
    }
    const event = parseOrThrow(OmniMixWebhookSchema, body);
    if (eventId && eventId !== event.eventId)
      throw new ApiError(400, 'invalid_request', 'X-OmniRecord-Event-Id does not match eventId.');
    await this.renders.applyWebhook(event);
  }
}
