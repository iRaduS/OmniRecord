"""RabbitMQ consumer loop.

Results go back to the orchestrator as `results.analyzer` events; this worker never touches
the database. TODO(M1): run handlers in a thread and ack via add_callback_threadsafe, so long
ffmpeg jobs don't block heartbeats.
"""

import json
import logging
import time

import pika
from pika.adapters.blocking_connection import BlockingChannel
from pydantic import ValidationError

from analyzer.config import Settings
from analyzer.envelope import JobEnvelope
from analyzer.handlers import HANDLERS, NonRetryableJobError
from analyzer.topology import (
    ANALYZER_JOB_TYPES,
    EXCHANGE_DLX,
    EXCHANGE_EVENTS,
    decide_retry,
    job_queue,
)

log = logging.getLogger("analyzer")
PERSISTENT = pika.BasicProperties(content_type="application/json", delivery_mode=2)


def _on_message(channel: BlockingChannel, method, _properties, body: bytes, settings: Settings):
    job_type = method.routing_key
    try:
        envelope = JobEnvelope.model_validate_json(body)
    except ValidationError as error:
        log.error("invalid envelope on %s: %s", job_type, error)
        channel.basic_publish(EXCHANGE_DLX, job_type, body, PERSISTENT)
        channel.basic_ack(method.delivery_tag)
        return

    try:
        result = HANDLERS[envelope.type](envelope)
        signal = {"jobId": str(envelope.jobId), "type": envelope.type, "result": result}
        channel.basic_publish(
            EXCHANGE_EVENTS, f"results.analyzer.{envelope.type}", json.dumps(signal), PERSISTENT
        )
    except Exception as error:  # noqa: BLE001 - every failure goes through the retry policy
        decision = decide_retry(
            envelope.type,
            envelope.attempt,
            max_attempts=settings.max_attempts,
            retryable=not isinstance(error, NonRetryableJobError),
        )
        if decision.kind == "retry":
            log.warning("job %s failed, retrying: %s", envelope.jobId, error)
            retry = envelope.model_copy(update={"attempt": decision.next_attempt})
            channel.basic_publish(
                decision.exchange, decision.routing_key, retry.model_dump_json(), PERSISTENT
            )
        else:
            log.error("job %s dead-lettered: %s", envelope.jobId, error)
            channel.basic_publish(decision.exchange, decision.routing_key, body, PERSISTENT)
    channel.basic_ack(method.delivery_tag)


def run(settings: Settings) -> None:
    while True:
        try:
            connection = pika.BlockingConnection(pika.URLParameters(settings.rabbitmq_url))
            channel = connection.channel()
            channel.basic_qos(prefetch_count=settings.analyzer_prefetch)
            for job_type in ANALYZER_JOB_TYPES:
                # Passive: the API owns the topology. Fails until the API has started once.
                channel.queue_declare(job_queue(job_type), passive=True)
                channel.basic_consume(
                    job_queue(job_type),
                    lambda ch, m, p, b: _on_message(ch, m, p, b, settings),
                )
            log.info("consuming %s", ", ".join(ANALYZER_JOB_TYPES))
            channel.start_consuming()
        except KeyboardInterrupt:
            return
        except Exception as error:  # noqa: BLE001 - reconnect on any broker problem
            log.warning("rabbitmq unavailable (%s), retrying in 5 s", error)
            time.sleep(5)
