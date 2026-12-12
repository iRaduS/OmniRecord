import type { z } from 'zod';
import { ApiErrorSchema, AuthTokenSchema } from '@omnirecord/contracts';

export const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:3000';
/**
 * Demo data: an in-browser fixture backend (the fictional Selene Arcade demo) instead of the API.
 * The env flag sets the default; the switch in the top bar overrides it per browser.
 */
const DEMO_KEY = 'omni-demo-data';
export function isDemo(): boolean {
  const saved = typeof localStorage !== 'undefined' ? localStorage.getItem(DEMO_KEY) : null;
  if (saved === 'on') return true;
  if (saved === 'off') return false;
  return import.meta.env.VITE_USE_FIXTURES === 'true';
}
export function setDemo(on: boolean) {
  localStorage.setItem(DEMO_KEY, on ? 'on' : 'off');
  // The saved organisation belongs to the other data source; start from the first one again.
  localStorage.removeItem('omni-org');
}

export class ApiFailure extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly status: number,
    readonly retryable: boolean,
  ) {
    super(message);
    this.name = 'ApiFailure';
  }
}

/** The access token lives in memory only (CLAUDE.md, auth). The refresh token is an httpOnly cookie. */
let accessToken: string | null = null;
export function setAccessToken(token: string | null) {
  accessToken = token;
}
export function hasAccessToken() {
  return accessToken !== null;
}

let refreshing: Promise<boolean> | null = null;
export async function refreshAccessToken(): Promise<boolean> {
  if (isDemo()) return true;
  refreshing ??= (async () => {
    try {
      const res = await fetch(`${API_URL}/v1/auth/refresh`, {
        method: 'POST',
        credentials: 'include',
      });
      if (!res.ok) return false;
      const parsed = AuthTokenSchema.safeParse(await res.json());
      if (!parsed.success) return false;
      accessToken = parsed.data.accessToken;
      return true;
    } catch {
      return false;
    } finally {
      setTimeout(() => (refreshing = null), 0);
    }
  })();
  return refreshing;
}

type Method = 'GET' | 'POST' | 'PATCH' | 'DELETE';

async function raw(
  method: Method,
  path: string,
  body?: unknown,
  retried = false,
): Promise<unknown> {
  if (isDemo()) {
    const { fixtureFetch } = await import('../fixtures/server');
    return fixtureFetch(method, path, body);
  }
  let res: Response;
  try {
    res = await fetch(`${API_URL}/v1${path}`, {
      method,
      credentials: 'include',
      headers: {
        ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiFailure(
      `Can't reach the API at ${API_URL}. Check your connection and try again.`,
      'network',
      0,
      true,
    );
  }
  if (res.status === 401 && !retried && !path.startsWith('/auth/')) {
    if (await refreshAccessToken()) return raw(method, path, body, true);
  }
  if (res.status === 204) return null;
  const json: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const err = ApiErrorSchema.safeParse(json);
    if (err.success)
      throw new ApiFailure(
        err.data.error.message,
        err.data.error.code,
        res.status,
        err.data.error.retryable,
      );
    throw new ApiFailure(
      `The API answered ${res.status} for ${path}.`,
      'http_error',
      res.status,
      res.status >= 500,
    );
  }
  return json;
}

/**
 * Server-sent events over fetch, so the Bearer token travels in a header (EventSource can't send
 * one). Calls `onEvent` for each event until the stream ends or `signal` aborts; refreshes the
 * access token once on a 401.
 */
export async function streamEvents(
  path: string,
  onEvent: (event: string, data: unknown) => void,
  signal: AbortSignal,
): Promise<void> {
  const open = () =>
    fetch(`${API_URL}/v1${path}`, {
      credentials: 'include',
      headers: {
        Accept: 'text/event-stream',
        ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
      },
      signal,
    });
  let res = await open();
  if (res.status === 401 && (await refreshAccessToken())) res = await open();
  if (!res.ok || !res.body)
    throw new ApiFailure(`The live stream answered ${res.status}.`, 'live', res.status, true);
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
      let event = 'message';
      let data = '';
      for (const line of chunk.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      }
      if (!data) continue; // comments (pings) and retry hints
      try {
        onEvent(event, JSON.parse(data));
      } catch {
        /* a malformed message is skipped */
      }
    }
  }
}

/** Every response is validated with its zod schema before it reaches a screen. */
export async function api<S extends z.ZodType>(
  schema: S,
  method: Method,
  path: string,
  body?: unknown,
): Promise<z.infer<S>> {
  const json = await raw(method, path, body);
  const parsed = schema.safeParse(json);
  if (!parsed.success) {
    console.error('Unexpected API response', path, parsed.error.issues);
    throw new ApiFailure(
      `The API sent an unexpected response for ${path}.`,
      'invalid_response',
      200,
      false,
    );
  }
  return parsed.data;
}

export function errorMessage(e: unknown): string {
  if (e instanceof ApiFailure) return e.message;
  if (e instanceof Error) return e.message;
  return 'The request failed.';
}

/**
 * PUT a file straight to storage with a presigned URL (files never pass through the API). XHR, for
 * real upload progress. Demo data has no storage, so there the progress is simulated.
 */
export function putToStorage(
  target: { putUrl: string; headers: Record<string, string> },
  file: File,
  onProgress: (fraction: number) => void,
): Promise<void> {
  if (isDemo()) {
    return new Promise((resolve) => {
      const started = Date.now();
      const tick = () => {
        const p = Math.min(1, (Date.now() - started) / 1800);
        onProgress(p);
        if (p < 1) setTimeout(tick, 120);
        else resolve();
      };
      tick();
    });
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('PUT', target.putUrl);
    Object.entries(target.headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () =>
      xhr.status >= 200 && xhr.status < 300
        ? resolve()
        : reject(
            new ApiFailure(
              `Storage refused the upload (${xhr.status}).`,
              'put_failed',
              xhr.status,
              true,
            ),
          );
    xhr.onerror = () =>
      reject(new ApiFailure('The connection to storage dropped.', 'network', 0, true));
    xhr.send(file);
  });
}
