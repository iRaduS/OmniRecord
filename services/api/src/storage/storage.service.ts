import { HeadBucketCommand, S3Client } from '@aws-sdk/client-s3';
import { Inject, Injectable } from '@nestjs/common';
import { API_ENV, type ApiEnv } from '../config/env';

export type StorageCheck = 'ok' | 'not_configured' | 'error';

/**
 * External S3 storage (RustFS on the Mac mini, docs/INFRA.md §5).
 * `internal` talks to S3_ENDPOINT for server-side calls; presigned URLs for browsers and
 * OmniMix must be signed against S3_PUBLIC_ENDPOINT (added with the upload endpoints).
 */
@Injectable()
export class StorageService {
  readonly internal?: S3Client;

  constructor(@Inject(API_ENV) private readonly env: ApiEnv) {
    if (env.S3_ENDPOINT && env.S3_ACCESS_KEY_ID && env.S3_SECRET_ACCESS_KEY) {
      this.internal = new S3Client({
        endpoint: env.S3_ENDPOINT,
        region: env.S3_REGION,
        forcePathStyle: env.S3_FORCE_PATH_STYLE,
        // S3-compatible stores (RustFS) reject the SDK's default extra checksums on
        // presigned browser uploads; only send them when an operation requires it.
        requestChecksumCalculation: 'WHEN_REQUIRED',
        responseChecksumValidation: 'WHEN_REQUIRED',
        credentials: {
          accessKeyId: env.S3_ACCESS_KEY_ID,
          secretAccessKey: env.S3_SECRET_ACCESS_KEY,
        },
      });
    }
  }

  async check(): Promise<StorageCheck> {
    if (!this.internal) return 'not_configured';
    try {
      await this.internal.send(new HeadBucketCommand({ Bucket: this.env.S3_BUCKET }), {
        abortSignal: AbortSignal.timeout(3000),
      });
      return 'ok';
    } catch {
      return 'error';
    }
  }
}
