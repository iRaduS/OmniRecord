import 'reflect-metadata';
import { NestFactory } from '@nestjs/core';
import { Logger } from 'nestjs-pino';
import { loadDotenv } from './config/env';
import { WorkerModule } from './worker.module';

async function bootstrap(): Promise<void> {
  loadDotenv();
  // No HTTP server: the worker only consumes RabbitMQ jobs.
  const app = await NestFactory.createApplicationContext(WorkerModule, { bufferLogs: true });
  app.useLogger(app.get(Logger));
  app.enableShutdownHooks();
}

void bootstrap();
