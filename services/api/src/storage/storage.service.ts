import {
  DeleteObjectCommand,
  GetObjectCommand,
  HeadBucketCommand,
  HeadObjectCommand,
  PutObjectCommand,
  S3Client,
  type S3ClientConfig,
} from '@aws-sdk/client-s3';
import { getSignedUrl } from '@aws-sdk/s3-request-presigner';
import { Inject, Injectable } from '@nestjs/common';
import { API_ENV, type ApiEnv } from '../config/env';
import { storageNotConfigured } from '../common/errors';
import { PRESIGN_TTL_S } from './keys';

export type StorageCheck = 'ok' | 'not_configured' | 'error';

export interface PresignedPut {
  url: string;
  headers: Record<string, string>;
  expiresAt: Date;
}

/** Who will call a presigned URL: browsers use S3_PUBLIC_ENDPOINT, OmniMix its own endpoint, 24 h. */
export type Audience = 'browser' | 'omnimix';

export interface ObjectHead {
  sizeBytes: number;
  contentType: string | null;
}

/**
 * External S3 storage (RustFS on the Mac mini, docs/INFRA.md §5). Files never pass through the API:
 * browsers and OmniMix get URLs presigned against S3_PUBLIC_ENDPOINT (SigV4 signs the host), and
 * server-side calls (HEAD, delete) go to S3_ENDPOINT.
 */
@Injectable()
export class StorageService {
  readonly internal?: S3Client;
  private readonly presigner?: S3Client;
  private readonly omnimixPresigner?: S3Client;

  constructor(@Inject(API_ENV) private readonly env: ApiEnv) {
    if (env.S3_ENDPOINT && env.S3_ACCESS_KEY_ID && env.S3_SECRET_ACCESS_KEY) {
      const base: S3ClientConfig = {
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
      };
      this.internal = new S3Client({ ...base, endpoint: env.S3_ENDPOINT });
      this.presigner = new S3Client({
        ...base,
        endpoint: env.S3_PUBLIC_ENDPOINT ?? env.S3_ENDPOINT,
      });
      this.omnimixPresigner = new S3Client({
        ...base,
        endpoint: env.OMNIMIX_S3_ENDPOINT ?? env.S3_PUBLIC_ENDPOINT ?? env.S3_ENDPOINT,
      });
    }
  }

  get configured(): boolean {
    return !!this.internal;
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

  /** A PUT the browser sends straight to S3. The Content-Type header is signed and must be sent. */
  async presignPut(
    key: string,
    contentType: string,
    audience: Audience = 'browser',
  ): Promise<PresignedPut> {
    const ttl = audience === 'omnimix' ? PRESIGN_TTL_S.omnimix : PRESIGN_TTL_S.put;
    const url = await getSignedUrl(
      this.signer(audience),
      new PutObjectCommand({ Bucket: this.env.S3_BUCKET, Key: key, ContentType: contentType }),
      { expiresIn: ttl, signableHeaders: new Set(['content-type']) },
    );
    return {
      url,
      headers: { 'Content-Type': contentType },
      expiresAt: new Date(Date.now() + ttl * 1000),
    };
  }

  async presignGet(
    key: string,
    audience: Audience = 'browser',
  ): Promise<{ url: string; expiresAt: Date }> {
    const ttl = audience === 'omnimix' ? PRESIGN_TTL_S.omnimix : PRESIGN_TTL_S.get;
    const url = await getSignedUrl(
      this.signer(audience),
      new GetObjectCommand({ Bucket: this.env.S3_BUCKET, Key: key }),
      { expiresIn: ttl },
    );
    return { url, expiresAt: new Date(Date.now() + ttl * 1000) };
  }

  private signer(audience: Audience): S3Client {
    return this.need(audience === 'omnimix' ? this.omnimixPresigner : this.presigner);
  }

  /** The object's size and type, or null when it isn't there. */
  async head(key: string): Promise<ObjectHead | null> {
    const client = this.need(this.internal);
    try {
      const res = await client.send(
        new HeadObjectCommand({ Bucket: this.env.S3_BUCKET, Key: key }),
        {
          abortSignal: AbortSignal.timeout(5000),
        },
      );
      return { sizeBytes: Number(res.ContentLength ?? 0), contentType: res.ContentType ?? null };
    } catch (err) {
      const status = (err as { $metadata?: { httpStatusCode?: number } }).$metadata?.httpStatusCode;
      if (status === 404 || (err as { name?: string }).name === 'NotFound') return null;
      throw err;
    }
  }

  /** A small object's body as text (EDLs, dossiers), or null when it isn't there. */
  async getText(key: string): Promise<string | null> {
    const client = this.need(this.internal);
    try {
      const res = await client.send(
        new GetObjectCommand({ Bucket: this.env.S3_BUCKET, Key: key }),
        { abortSignal: AbortSignal.timeout(10_000) },
      );
      return (await res.Body?.transformToString('utf-8')) ?? null;
    } catch (err) {
      const status = (err as { $metadata?: { httpStatusCode?: number } }).$metadata?.httpStatusCode;
      if (status === 404 || (err as { name?: string }).name === 'NoSuchKey') return null;
      throw err;
    }
  }

  /** Deletes objects; a missing key is not an error. */
  async remove(keys: Array<string | null | undefined>): Promise<void> {
    const client = this.need(this.internal);
    for (const key of keys) {
      if (!key) continue;
      await client.send(new DeleteObjectCommand({ Bucket: this.env.S3_BUCKET, Key: key }));
    }
  }

  private need(client: S3Client | undefined): S3Client {
    if (!client) throw storageNotConfigured();
    return client;
  }
}
