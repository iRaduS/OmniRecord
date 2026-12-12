import type { FastifyReply, FastifyRequest } from 'fastify';

const PING_MS = 20_000;

/**
 * Turns a request into a server-sent events stream: keeps the CORS headers the plugin already set,
 * pings every 20 s so proxies keep it open, and calls `onClose` when the client goes away.
 */
export function openSse(req: FastifyRequest, reply: FastifyReply, onClose: () => void) {
  reply.hijack();
  const raw = reply.raw;
  raw.writeHead(200, {
    ...(reply.getHeaders() as Record<string, string>),
    'content-type': 'text/event-stream; charset=utf-8',
    'cache-control': 'no-store',
    connection: 'keep-alive',
    'x-accel-buffering': 'no',
  });
  raw.write('retry: 3000\n\n');
  const send = (event: string, data: unknown) => {
    if (!raw.writableEnded) raw.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  };
  const ping = setInterval(() => {
    if (!raw.writableEnded) raw.write(': ping\n\n');
  }, PING_MS);
  ping.unref();
  req.raw.on('close', () => {
    clearInterval(ping);
    onClose();
  });
  send('ready', {});
  return send;
}
