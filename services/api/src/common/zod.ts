import {
  Body,
  Injectable,
  Param,
  type PipeTransform,
  Query,
  applyDecorators,
} from '@nestjs/common';
import { ApiBody, ApiResponse } from '@nestjs/swagger';
import type { SchemaObject } from '@nestjs/swagger/dist/interfaces/open-api-spec.interface';
import { z } from 'zod';
import { ApiError, notFound } from './errors';

/** One readable line per issue, path first; values are never echoed back. */
export function describeIssues(error: z.ZodError): string {
  return error.issues
    .slice(0, 5)
    .map((i) => (i.path.length ? `${i.path.join('.')}: ${i.message}` : i.message))
    .join('; ');
}

export function parseOrThrow<S extends z.ZodType>(schema: S, value: unknown): z.output<S> {
  const result = schema.safeParse(value);
  if (!result.success) throw new ApiError(400, 'invalid_request', describeIssues(result.error));
  return result.data;
}

/** Validates a body or query with a contracts schema: the same schema the client uses. */
@Injectable()
export class ZodPipe<S extends z.ZodType> implements PipeTransform<unknown, z.output<S>> {
  constructor(private readonly schema: S) {}
  transform(value: unknown): z.output<S> {
    return parseOrThrow(this.schema, value ?? {});
  }
}

function jsonSchema(schema: z.ZodType, io: 'input' | 'output'): SchemaObject {
  try {
    return z.toJSONSchema(schema, { io, unrepresentable: 'any' }) as SchemaObject;
  } catch {
    return { type: 'object' };
  }
}

/** `@ZBody(Schema)`: validated body, documented in Swagger from the same schema. */
export const ZBody = (schema: z.ZodType) => Body(new ZodPipe(schema));
export const ZQuery = (schema: z.ZodType) => Query(new ZodPipe(schema));
export const ApiZodBody = (schema: z.ZodType) => ApiBody({ schema: jsonSchema(schema, 'input') });
export const ApiZodResponse = (schema: z.ZodType, status = 200) =>
  applyDecorators(ApiResponse({ status, schema: jsonSchema(schema, 'output') }));

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
export const isUuid = (value: unknown): value is string =>
  typeof value === 'string' && UUID.test(value);

/** Route ids: anything that isn't a UUID can't exist, so it is a 404 like any unknown id. */
@Injectable()
export class UuidPipe implements PipeTransform<string, string> {
  transform(value: string): string {
    if (!isUuid(value)) throw notFound();
    return value.toLowerCase();
  }
}
export const IdParam = (name: string) => Param(name, UuidPipe);
