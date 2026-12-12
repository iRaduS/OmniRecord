import 'reflect-metadata';
import { NestFactory } from '@nestjs/core';
import { FastifyAdapter, type NestFastifyApplication } from '@nestjs/platform-fastify';
import { DocumentBuilder, SwaggerModule } from '@nestjs/swagger';
import { Logger } from 'nestjs-pino';
import { AppModule } from './app.module';
import { API_ENV, type ApiEnv, loadDotenv } from './config/env';

async function bootstrap(): Promise<void> {
  loadDotenv();
  const app = await NestFactory.create<NestFastifyApplication>(
    AppModule,
    new FastifyAdapter({ trustProxy: true }),
    { bufferLogs: true, rawBody: true },
  );
  app.useLogger(app.get(Logger));
  const env = app.get<ApiEnv>(API_ENV);

  app.setGlobalPrefix('v1');
  // @fastify/cors allows only GET, HEAD and POST unless told otherwise; the admin PATCHes clips,
  // personas, links and artists.
  app.enableCors({
    origin: env.APP_ORIGINS,
    credentials: true,
    methods: ['GET', 'HEAD', 'POST', 'PATCH', 'PUT', 'DELETE'],
  });
  app.enableShutdownHooks();

  const document = SwaggerModule.createDocument(
    app,
    new DocumentBuilder()
      .setTitle('OmniRecord API')
      .setDescription('See docs/API.md for the full surface.')
      .setVersion('0.1.0')
      .addBearerAuth()
      .build(),
  );
  SwaggerModule.setup('docs', app, document);

  await app.listen({ port: env.API_PORT, host: '0.0.0.0' });
}

void bootstrap();
