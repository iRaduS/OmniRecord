import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { describe, it } from 'node:test';
import { parseApiEnv } from '../src/config/env';

const secret = () => randomBytes(32).toString('base64url');

const valid = () => ({
  DATABASE_URL: 'postgresql://omni:pw@localhost:5432/omnirecord',
  RABBITMQ_URL: 'amqp://omni:pw@localhost:5672',
  JWT_SECRET: secret(),
  APP_ORIGINS: 'http://localhost:5174, http://localhost:5175',
  PUBLIC_UPLOAD_URL: 'http://localhost:5175',
  LINK_TOKEN_KEY: secret(),
  IP_HASH_SALT: secret(),
  OMNIMIX_URL: 'http://localhost:8090',
  OMNIMIX_API_KEY: secret(),
  OMNIMIX_WEBHOOK_SECRET: secret(),
  INGESTION_URL: 'http://localhost:8091',
  INGESTION_API_KEY: secret(),
  INGESTION_WEBHOOK_SECRET: secret(),
});

describe('API environment', () => {
  it('parses a valid environment with defaults', () => {
    const env = parseApiEnv(valid());
    assert.equal(env.API_PORT, 3000);
    assert.equal(env.ALLOW_SIGNUP, false);
    assert.deepEqual(env.APP_ORIGINS, ['http://localhost:5174', 'http://localhost:5175']);
    assert.equal(env.S3_ENDPOINT, undefined);
  });

  it('treats blank S3 values as not configured', () => {
    const env = parseApiEnv({ ...valid(), S3_ENDPOINT: '', S3_ACCESS_KEY_ID: '' });
    assert.equal(env.S3_ENDPOINT, undefined);
    assert.equal(env.S3_ACCESS_KEY_ID, undefined);
  });

  it('parses booleans from strings', () => {
    assert.equal(parseApiEnv({ ...valid(), ALLOW_SIGNUP: 'true' }).ALLOW_SIGNUP, true);
  });

  it('rejects a link token key that is not 32 bytes', () => {
    assert.throws(() => parseApiEnv({ ...valid(), LINK_TOKEN_KEY: 'short' }), /LINK_TOKEN_KEY/);
  });

  it('rejects a missing database URL with a readable error', () => {
    const { DATABASE_URL: _omit, ...rest } = valid();
    assert.throws(() => parseApiEnv(rest), /DATABASE_URL/);
  });
});
