// Writes every cross-language schema to dist/json-schema/<name>.json, so the Python analyzer
// and colleagues' services can validate against the exact same definitions.
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { z } from 'zod';
import {
  AnalyzerResultMessageSchema,
  CandidateAnalyzePayloadSchema,
  EdlSchema,
  FanbaseFactsSchema,
  IngestionRequestPayloadSchema,
  IngestionRequestSchema,
  IngestionResultSchema,
  IngestionWebhookSchema,
  JobEnvelopeSchema,
  MediaProbePayloadSchema,
  MediaProbeResultSchema,
  OmniMixJobRequestSchema,
  OmniMixJobStatusSchema,
  OmniMixWebhookSchema,
  PersonaCardSchema,
  SwarmConfigSchema,
  VerdictSchema,
} from '../src';

const schemas: Record<string, z.ZodType> = {
  'job-envelope': JobEnvelopeSchema,
  'media-probe-payload': MediaProbePayloadSchema,
  'candidate-analyze-payload': CandidateAnalyzePayloadSchema,
  'persona-card': PersonaCardSchema,
  'fanbase-facts': FanbaseFactsSchema,
  verdict: VerdictSchema,
  'swarm-config': SwarmConfigSchema,
  'omnimix-job-request': OmniMixJobRequestSchema,
  'omnimix-job-status': OmniMixJobStatusSchema,
  'omnimix-webhook': OmniMixWebhookSchema,
  edl: EdlSchema,
  'ingestion-request': IngestionRequestSchema,
  'ingestion-webhook': IngestionWebhookSchema,
  'ingestion-request-payload': IngestionRequestPayloadSchema,
  'ingestion-result': IngestionResultSchema,
  'media-probe-result': MediaProbeResultSchema,
  'analyzer-result-message': AnalyzerResultMessageSchema,
};

const out = resolve(__dirname, '..', 'dist', 'json-schema');
mkdirSync(out, { recursive: true });
for (const [name, schema] of Object.entries(schemas)) {
  const json = z.toJSONSchema(schema, { io: 'input', unrepresentable: 'any' });
  writeFileSync(resolve(out, `${name}.json`), JSON.stringify(json, null, 2) + '\n');
}
console.log(`Exported ${Object.keys(schemas).length} JSON Schemas to dist/json-schema/`);
