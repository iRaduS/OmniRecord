import { GetObjectCommand, S3Client } from '@aws-sdk/client-s3';
import { Inject, Injectable } from '@nestjs/common';
import { WORKER_ENV, type WorkerEnv } from './config/env';

/**
 * Read-only S3 access for the swarm: candidate dossiers and keyframes written by the analyzer.
 * Server-side, so it uses S3_ENDPOINT (never the public endpoint).
 */
@Injectable()
export class StorageReader {
  private readonly client?: S3Client;
  private readonly bucket: string;

  constructor(@Inject(WORKER_ENV) env: WorkerEnv) {
    this.bucket = env.S3_BUCKET;
    if (env.S3_ENDPOINT && env.S3_ACCESS_KEY_ID && env.S3_SECRET_ACCESS_KEY)
      this.client = new S3Client({
        endpoint: env.S3_ENDPOINT,
        region: env.S3_REGION,
        forcePathStyle: env.S3_FORCE_PATH_STYLE,
        requestChecksumCalculation: 'WHEN_REQUIRED',
        responseChecksumValidation: 'WHEN_REQUIRED',
        credentials: {
          accessKeyId: env.S3_ACCESS_KEY_ID,
          secretAccessKey: env.S3_SECRET_ACCESS_KEY,
        },
      });
  }

  /** The object's bytes, or null when it isn't there. */
  async get(key: string): Promise<Buffer | null> {
    if (!this.client) throw new Error('S3 is not configured for the swarm worker (S3_*)');
    try {
      const res = await this.client.send(new GetObjectCommand({ Bucket: this.bucket, Key: key }), {
        abortSignal: AbortSignal.timeout(20_000),
      });
      const bytes = await res.Body?.transformToByteArray();
      return bytes ? Buffer.from(bytes) : null;
    } catch (err) {
      const status = (err as { $metadata?: { httpStatusCode?: number } }).$metadata?.httpStatusCode;
      if (status === 404 || (err as { name?: string }).name === 'NoSuchKey') return null;
      throw err;
    }
  }
}
