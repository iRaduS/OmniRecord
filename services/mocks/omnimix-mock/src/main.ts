import { OmniMixJobRequestSchema } from '@omnirecord/contracts';
import Fastify from 'fastify';

// Stand-in for OmniMix-1 implementing docs/contracts/omnimix.md (full behaviour lands with M3).
const app = Fastify({ logger: { level: process.env.LOG_LEVEL ?? 'info' } });

const notImplemented = {
  error: {
    code: 'not_implemented',
    message:
      'omnimix-mock only validates requests for now; full behaviour lands with M3 (docs/ROADMAP.md)',
    retryable: false,
  },
};

app.get('/health', async () => ({ status: 'ok', service: 'omnimix-mock' }));

app.post('/v1/jobs', async (request, reply) => {
  const parsed = OmniMixJobRequestSchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.status(400).send({
      error: { code: 'invalid_request', message: parsed.error.message, retryable: false },
    });
  }
  return reply.status(501).send(notImplemented);
});

app.get('/v1/jobs/:jobId', async (_request, reply) => reply.status(501).send(notImplemented));

const port = Number(process.env.PORT ?? 8090);
app.listen({ port, host: '0.0.0.0' }).catch((error: unknown) => {
  app.log.error(error);
  process.exit(1);
});
