import { Inject, Injectable, type OnModuleDestroy } from '@nestjs/common';
import { QueueClient } from '@omnirecord/queue';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { API_ENV, type ApiEnv } from '../config/env';

/** The API's RabbitMQ client: asserts the topology on connect, publishes jobs and signals. */
@Injectable()
export class QueueService implements OnModuleDestroy {
  readonly client: QueueClient;

  constructor(
    @Inject(API_ENV) env: ApiEnv,
    @InjectPinoLogger(QueueService.name) logger: PinoLogger,
  ) {
    this.client = new QueueClient(env.RABBITMQ_URL, logger);
  }

  async onModuleDestroy(): Promise<void> {
    await this.client.close();
  }
}
