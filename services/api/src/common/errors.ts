import { HttpException } from '@nestjs/common';

/**
 * Every API error has one shape: `{ error: { code, message, retryable } }` (docs/API.md). Messages are
 * written for the person reading them in the admin or on the fan page, and never echo request values.
 */
export class ApiError extends HttpException {
  constructor(
    status: number,
    readonly code: string,
    message: string,
    readonly retryable = false,
    /** Seconds; sent as Retry-After by the exception filter. */
    readonly retryAfterS?: number,
  ) {
    super({ error: { code, message, retryable } }, status);
  }
}

export const unauthorized = (message = 'Sign in to continue.') =>
  new ApiError(401, 'unauthorized', message);

export const forbidden = (message: string) => new ApiError(403, 'forbidden', message);

/** Also what a member of another org gets: we never confirm that someone else's resource exists. */
export const notFound = (what = 'This resource') =>
  new ApiError(
    404,
    'not_found',
    `${what} does not exist or you are not a member of its organisation.`,
  );

export const conflict = (code: string, message: string) => new ApiError(409, code, message);

export const unprocessable = (code: string, message: string) => new ApiError(422, code, message);

export const rateLimited = (retryAfterS: number) =>
  new ApiError(
    429,
    'rate_limited',
    `Too many attempts. Try again in ${retryAfterS} second${retryAfterS === 1 ? '' : 's'}.`,
    true,
    retryAfterS,
  );

export const storageNotConfigured = () =>
  new ApiError(
    503,
    'storage_not_configured',
    'File storage is not configured on this server (S3_* settings).',
    false,
  );
