import { type ArgumentsHost, Catch, type ExceptionFilter, HttpException } from '@nestjs/common';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { PinoLogger } from 'nestjs-pino';
import { ApiError } from './errors';

const CODE_BY_STATUS: Record<number, string> = {
  400: 'invalid_request',
  401: 'unauthorized',
  403: 'forbidden',
  404: 'not_found',
  405: 'method_not_allowed',
  409: 'conflict',
  413: 'payload_too_large',
  415: 'unsupported_media_type',
  422: 'unprocessable',
  429: 'rate_limited',
};

/** Maps every thrown error to `{ error: { code, message, retryable } }`. Logs 5xx without bodies. */
@Catch()
export class ApiErrorFilter implements ExceptionFilter {
  constructor(private readonly logger: PinoLogger) {
    logger.setContext('ApiErrorFilter');
  }

  catch(exception: unknown, host: ArgumentsHost): void {
    const ctx = host.switchToHttp();
    const reply = ctx.getResponse<FastifyReply>();
    const request = ctx.getRequest<FastifyRequest>();

    if (exception instanceof ApiError) {
      if (exception.retryAfterS) reply.header('retry-after', String(exception.retryAfterS));
      void reply.status(exception.getStatus()).send(exception.getResponse());
      return;
    }

    let status = 500;
    let message = 'Something went wrong on our side. Try again in a moment.';
    if (exception instanceof HttpException) {
      status = exception.getStatus();
      if (status < 500) message = exception.message;
    } else if (isFastifyError(exception) && exception.statusCode < 500) {
      status = exception.statusCode;
      message = exception.message;
    }

    if (status >= 500) {
      this.logger.error(
        { err: exception, method: request.method, url: request.routeOptions?.url ?? request.url },
        'unhandled error',
      );
    }
    void reply.status(status).send({
      error: { code: CODE_BY_STATUS[status] ?? 'internal', message, retryable: status >= 500 },
    });
  }
}

function isFastifyError(e: unknown): e is { statusCode: number; message: string } {
  return (
    typeof e === 'object' &&
    e !== null &&
    typeof (e as { statusCode?: unknown }).statusCode === 'number' &&
    typeof (e as { message?: unknown }).message === 'string'
  );
}
