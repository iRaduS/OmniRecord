import { IngestionRequestSchema } from '@omnirecord/contracts';
import Fastify from 'fastify';

// Stand-in for the ingestion service implementing docs/contracts/ingestion.md (full behaviour lands with M3).
const app = Fastify({ logger: { level: process.env.LOG_LEVEL ?? 'info' } });

const notImplemented = {
  error: {
    code: 'not_implemented',
    message:
      'ingestion-mock only validates requests for now; full behaviour lands with M3 (docs/ROADMAP.md)',
    retryable: false,
  },
};

app.get('/health', async () => ({ status: 'ok', service: 'ingestion-mock' }));

app.post('/v1/requests', async (request, reply) => {
  const parsed = IngestionRequestSchema.safeParse(request.body);
  if (!parsed.success) {
    return reply.status(400).send({
      error: { code: 'invalid_request', message: parsed.error.message, retryable: false },
    });
  }
  return reply.status(501).send(notImplemented);
});

const port = Number(process.env.PORT ?? 8091);
app.listen({ port, host: '0.0.0.0' }).catch((error: unknown) => {
  app.log.error(error);
  process.exit(1);
});
