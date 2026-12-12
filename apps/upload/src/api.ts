import type { z } from 'zod';
import {
  ApiErrorSchema,
  CreatedSubmissionSchema,
  LinkInfoSchema,
  RetryClipSchema,
  SubmissionStatusSchema,
  type PresignedPut,
} from '@omnirecord/contracts';

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:3000';
export const USE_FIXTURES = import.meta.env.VITE_USE_FIXTURES === 'true';

export class ApiFailure extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly retryable: boolean,
  ) {
    super(message);
  }
}

async function call<S extends z.ZodType>(
  schema: S,
  method: string,
  path: string,
  body?: unknown,
  token?: string,
): Promise<z.infer<S>> {
  let json: unknown;
  if (USE_FIXTURES) {
    const { fixture } = await import('./fixtures');
    json = await fixture(method, path, body);
  } else {
    let res: Response;
    try {
      res = await fetch(`${API_URL}/v1${path}`, {
        method,
        headers: {
          ...(body ? { 'Content-Type': 'application/json' } : {}),
          ...(token ? { 'X-Submission-Token': token } : {}),
        },
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch {
      throw new ApiFailure(
        'No connection. Your clips will continue when it is back.',
        'network',
        true,
      );
    }
    json = await res.json().catch(() => null);
    if (!res.ok) {
      const err = ApiErrorSchema.safeParse(json);
      throw err.success
        ? new ApiFailure(err.data.error.message, err.data.error.code, err.data.error.retryable)
        : new ApiFailure(
            'Something on our side failed. Try again in a moment.',
            'http_error',
            res.status >= 500,
          );
    }
  }
  const parsed = schema.safeParse(json);
  if (!parsed.success)
    throw new ApiFailure(
      'The server sent something unexpected. Try again in a moment.',
      'invalid_response',
      true,
    );
  return parsed.data;
}

export const getLink = (token: string) => call(LinkInfoSchema, 'GET', `/public/links/${token}`);
export const createSubmission = (token: string, body: unknown) =>
  call(CreatedSubmissionSchema, 'POST', `/public/links/${token}/submissions`, body);
export const completeSubmission = (id: string, token: string, uploadedClipIds: string[]) =>
  call(
    SubmissionStatusSchema,
    'POST',
    `/public/submissions/${id}/complete`,
    { uploadedClipIds },
    token,
  );
/** A new presigned PUT; when the fan picked a different file, its details come along. */
export const retryClip = (
  id: string,
  token: string,
  clipId: string,
  file?: { filename: string; mime: string; sizeBytes: number },
) =>
  call(
    RetryClipSchema,
    'POST',
    `/public/submissions/${id}/clips/${clipId}/retry`,
    file ?? {},
    token,
  );
export const getSubmission = (id: string, token: string) =>
  call(SubmissionStatusSchema, 'GET', `/public/submissions/${id}`, undefined, token);

/** PUT straight to S3 with the presigned URL. XHR, because fetch has no upload progress. */
export function putFile(
  target: PresignedPut,
  file: File,
  onProgress: (p: number) => void,
  signal: AbortSignal,
): Promise<void> {
  if (USE_FIXTURES)
    return import('./fixtures').then((f) => f.fakePut(target, file, onProgress, signal));
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('PUT', target.putUrl);
    Object.entries(target.headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () =>
      xhr.status >= 200 && xhr.status < 300
        ? resolve()
        : reject(new ApiFailure(`Upload failed (${xhr.status}).`, 'put_failed', true));
    xhr.onerror = () => reject(new ApiFailure('The connection dropped.', 'network', true));
    signal.addEventListener('abort', () => xhr.abort());
    xhr.send(file);
  });
}

/**
 * Server-sent events for the fan's own submission (`GET /public/submissions/:id/live`): calls
 * `onChange` whenever one of its clips arrives or is checked, until `signal` aborts or the stream
 * ends. Throws when the stream can't open, so the page falls back to polling.
 */
export async function watchSubmission(
  id: string,
  token: string,
  onChange: () => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_URL}/v1/public/submissions/${id}/live`, {
    headers: { Accept: 'text/event-stream', 'X-Submission-Token': token },
    signal,
  });
  if (!res.ok || !res.body) throw new ApiFailure('Live updates are unavailable.', 'live', true);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value.replace(/\r\n/g, '\n');
    let cut: number;
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const chunk = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      if (chunk.split('\n').some((line) => line.trim() === 'event: change')) onChange();
    }
  }
}
