import { Inject, Injectable } from '@nestjs/common';
import {
  OmniMixJobStatusSchema,
  type OmniMixJobRequest,
  type OmniMixJobStatus,
} from '@omnirecord/contracts';
import { NonRetryableJobError } from '@omnirecord/queue';
import { API_ENV, type ApiEnv } from '../config/env';

const RETRYABLE_4XX = [408, 425, 429];

/** Outbound calls to OmniMix-1 (docs/contracts/omnimix.md), authenticated with OMNIMIX_API_KEY. */
@Injectable()
export class OmniMixClient {
  constructor(@Inject(API_ENV) private readonly env: ApiEnv) {}

  /** `POST /v1/jobs`: 202 (new) and 200 (replay) succeed; other 4xx are permanent, the rest retry. */
  async submit(body: OmniMixJobRequest): Promise<void> {
    const res = await this.call('POST', '/v1/jobs', body);
    if (res.ok) return;
    const reason = `OmniMix answered ${res.status}: ${await readError(res)}`;
    if (res.status < 500 && !RETRYABLE_4XX.includes(res.status))
      throw new NonRetryableJobError(reason);
    throw new Error(reason);
  }

  /** `GET /v1/jobs/{jobId}`; null when OmniMix doesn't know the job. */
  async status(jobId: string): Promise<OmniMixJobStatus | null> {
    const res = await this.call('GET', `/v1/jobs/${jobId}`);
    if (res.status === 404) return null;
    if (!res.ok) throw new Error(`OmniMix answered ${res.status}: ${await readError(res)}`);
    return OmniMixJobStatusSchema.parse(await res.json());
  }

  async cancel(jobId: string): Promise<void> {
    await this.call('POST', `/v1/jobs/${jobId}/cancel`);
  }

  private call(method: 'GET' | 'POST', path: string, body?: unknown): Promise<Response> {
    return fetch(`${this.env.OMNIMIX_URL.replace(/\/+$/, '')}${path}`, {
      method,
      headers: {
        authorization: `Bearer ${this.env.OMNIMIX_API_KEY}`,
        ...(body === undefined ? {} : { 'content-type': 'application/json' }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(15_000),
    });
  }
}

async function readError(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { error?: { code?: string; message?: string } };
    return [body.error?.code, body.error?.message].filter(Boolean).join(' ') || res.statusText;
  } catch {
    return res.statusText;
  }
}
