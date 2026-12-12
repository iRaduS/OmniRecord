#!/usr/bin/env node
// Creates .env from .env.example:
// - every __GENERATE__ value becomes a random secret (base64url, 32 bytes)
// - DATABASE_URL and RABBITMQ_URL are derived from the POSTGRES_* / RABBITMQ_* values
// Usage: yarn env:init [--force]
import { randomBytes } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const example = resolve(root, '.env.example');
const target = resolve(root, '.env');
const force = process.argv.includes('--force');

if (existsSync(target) && !force) {
  console.error('.env already exists. Re-run with --force to overwrite it.');
  process.exit(1);
}

let generated = 0;
const lines = readFileSync(example, 'utf8')
  .replace(/__GENERATE__/g, () => {
    generated += 1;
    return randomBytes(32).toString('base64url');
  })
  .split('\n');

const values = Object.fromEntries(
  lines
    .filter((line) => /^[A-Z0-9_]+=/.test(line))
    .map((line) => [line.slice(0, line.indexOf('=')), line.slice(line.indexOf('=') + 1)]),
);

const enc = encodeURIComponent;
const derived = {
  DATABASE_URL: `postgresql://${enc(values.POSTGRES_USER)}:${enc(values.POSTGRES_PASSWORD)}@localhost:${values.POSTGRES_PORT}/${values.POSTGRES_DB}`,
  RABBITMQ_URL: `amqp://${enc(values.RABBITMQ_USER)}:${enc(values.RABBITMQ_PASSWORD)}@localhost:5672`,
};

const content = lines
  .map((line) => {
    const key = line.slice(0, line.indexOf('='));
    return key in derived ? `${key}=${derived[key]}` : line;
  })
  .join('\n');

writeFileSync(target, content, { mode: 0o600 });
console.log(
  `Wrote .env (${generated} generated secrets, database and broker URLs derived). Fill in S3 values from the RustFS handoff when you have them.`,
);
