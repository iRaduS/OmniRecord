"""RabbitMQ consumer.

pika's BlockingConnection is not thread-safe and only sends heartbeats while its I/O loop runs.
So the I/O thread only receives deliveries and hands them to a worker thread. The worker thread
runs the handler (an ffmpeg transcode, a scrape that takes minutes) and turns the outcome into a
list of publishes. It then schedules `_finish` back on the I/O thread with
`add_callback_threadsafe`, which publishes and acks. Heartbeats keep flowing meanwhile.

Results go back to the orchestrator as `results.analyzer.<type>` on omnirecord.events; this worker
never touches the database. Every job ends in exactly one of: a result, a retry, or a result plus a
copy in `jobs.<type>.dlq`.
"""

import functools
import json
import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pika
from pika.adapters.blocking_connection import BlockingChannel, BlockingConnection
from pydantic import ValidationError

from analyzer.config import Settings
from analyzer.envelope import JobEnvelope, ResultMessage
from analyzer.jobs import JobContext, JobHandler, NonRetryableJobError
from analyzer.logs import clear_job_context, set_job_context
from analyzer.topology import (
    EXCHANGE_DLX,
    EXCHANGE_EVENTS,
    EXCHANGE_RETRY,
    decide_retry,
    job_queue,
    result_routing_key,
)

log = logging.getLogger("analyzer.worker")
MAX_ERROR_CHARS = 500


@dataclass(frozen=True)
class Exchanges:
    events: str = EXCHANGE_EVENTS
    retry: str = EXCHANGE_RETRY
    dlx: str = EXCHANGE_DLX


@dataclass(frozen=True)
class Publish:
    exchange: str
    routing_key: str
    body: bytes
    headers: dict[str, Any] = field(default_factory=dict)

    def properties(self) -> pika.BasicProperties:
        return pika.BasicProperties(
            content_type="application/json", delivery_mode=2, headers=self.headers or None
        )


def _short(error: BaseException | str) -> str:
    if isinstance(error, BaseException):
        return (str(error) or type(error).__name__)[:MAX_ERROR_CHARS]
    return error[:MAX_ERROR_CHARS]


def _dead_letter(job_type: str, body: bytes, error: str, exchanges: Exchanges) -> Publish:
    headers = {"x-error": _short(error), "x-failed-at": datetime.now(UTC).isoformat()}
    return Publish(exchanges.dlx, job_type, body, headers)


def _result(envelope: JobEnvelope, result: Any, exchanges: Exchanges) -> Publish:
    message = ResultMessage.for_job(envelope, result)
    body = json.dumps(message.to_wire()).encode()
    return Publish(exchanges.events, result_routing_key(envelope.type), body)


def process(
    job_type: str,
    body: bytes,
    handlers: Mapping[str, JobHandler],
    ctx: JobContext,
    *,
    exchanges: Exchanges = Exchanges(),
) -> list[Publish]:
    """Run one delivery and say what to publish before it is acked. Never raises."""
    try:
        envelope = JobEnvelope.model_validate_json(body)
    except ValidationError as error:
        log.error("invalid envelope on %s: %s", job_type, error)
        return [_dead_letter(job_type, body, f"invalid envelope: {error}", exchanges)]

    handler = handlers.get(envelope.type)
    if handler is None or envelope.type != job_type:
        message = f"job type {envelope.type!r} arrived on the {job_type} queue"
        log.error(message)
        return [_dead_letter(job_type, body, message, exchanges)]

    set_job_context(
        jobId=str(envelope.job_id), type=envelope.type, correlationId=envelope.correlation_id
    )
    started = time.monotonic()
    try:
        result = handler.run(envelope, ctx)
        log.info("job done in %.1f s", time.monotonic() - started)
        return [_result(envelope, result, exchanges)]
    except NonRetryableJobError as error:
        log.error("job failed, not retrying: %s", _short(error))
        publishes = []
        result = error.result
        if result is None and handler.failed is not None:
            result = handler.failed(envelope, error.code, _short(error), False)
        if result is not None:
            publishes.append(_result(envelope, result, exchanges))
        publishes.append(_dead_letter(envelope.type, body, str(error), exchanges))
        return publishes
    except Exception as error:  # noqa: BLE001 - every other failure goes through the retry policy
        decision = decide_retry(
            envelope.type, envelope.attempt, max_attempts=ctx.settings.max_attempts
        )
        if decision.kind == "retry":
            log.warning(
                "attempt %d failed, retrying in %d s: %s",
                envelope.attempt,
                (decision.delay_ms or 0) // 1000,
                _short(error),
                exc_info=error,
            )
            retry = envelope.model_copy(update={"attempt": decision.next_attempt})
            body_next = json.dumps(retry.model_dump(mode="json", by_alias=True)).encode()
            return [Publish(decision.exchange, decision.routing_key, body_next)]
        log.error("attempt %d failed, giving up: %s", envelope.attempt, _short(error))
        publishes = []
        if handler.failed is not None:
            code = getattr(error, "code", None) or "retries_exhausted"
            failed = handler.failed(envelope, code, _short(error), True)
            publishes.append(_result(envelope, failed, exchanges))
        publishes.append(_dead_letter(envelope.type, body, str(error), exchanges))
        return publishes
    finally:
        clear_job_context()


class Consumer:
    """Consumes the configured job types, one worker thread per job in flight (= prefetch)."""

    def __init__(
        self,
        settings: Settings,
        handlers: Mapping[str, JobHandler],
        ctx: JobContext,
        *,
        queues: Mapping[str, str] | None = None,
        exchanges: Exchanges = Exchanges(),
        process_fn: Callable[..., list[Publish]] = process,
    ):
        self.settings = settings
        self.handlers = handlers
        self.ctx = ctx
        self.queues = dict(queues or {t: job_queue(t) for t in settings.job_types})
        self.exchanges = exchanges
        self.process_fn = process_fn
        self.threads = max(1, settings.analyzer_prefetch)
        self.executor = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="job")
        self.connection: BlockingConnection | None = None
        self.channel: BlockingChannel | None = None
        self.stopping = False

    # -- I/O thread -------------------------------------------------------------------------

    def on_message(self, channel: BlockingChannel, method, _properties, body: bytes, job_type: str):
        connection = channel.connection
        self.executor.submit(self._work, connection, channel, method.delivery_tag, job_type, body)

    def _finish(self, channel: BlockingChannel, delivery_tag: int, publishes: list[Publish]):
        if not channel.is_open:
            log.warning("channel closed before ack; the job will be redelivered")
            return
        for p in publishes:
            channel.basic_publish(p.exchange, p.routing_key, p.body, p.properties())
        channel.basic_ack(delivery_tag)

    # -- worker thread ----------------------------------------------------------------------

    def _work(self, connection, channel, delivery_tag: int, job_type: str, body: bytes) -> None:
        try:
            publishes = self.process_fn(
                job_type, body, self.handlers, self.ctx, exchanges=self.exchanges
            )
        except Exception:  # process() never raises; this guards the guard
            log.exception("unexpected error processing a delivery; leaving it unacked")
            return
        try:
            connection.add_callback_threadsafe(
                functools.partial(self._finish, channel, delivery_tag, publishes)
            )
        except Exception as error:  # noqa: BLE001 - connection gone: the broker redelivers
            log.warning("connection closed before ack (%s); the job will be redelivered", error)

    # -- lifecycle --------------------------------------------------------------------------

    def consume(self) -> None:
        """One connection's lifetime. Returns after stop(); raises when the connection fails."""
        self.connection = pika.BlockingConnection(pika.URLParameters(self.settings.rabbitmq_url))
        try:
            self.channel = self.connection.channel()
            self.channel.confirm_delivery()
            self.channel.basic_qos(prefetch_count=self.threads)
            for job_type, queue in self.queues.items():
                # Passive: the API owns the topology. Fails until the API has started once.
                self.channel.queue_declare(queue, passive=True)
                self.channel.basic_consume(
                    queue, functools.partial(self.on_message, job_type=job_type), auto_ack=False
                )
            log.info("consuming %s with %d worker thread(s)", ", ".join(self.queues), self.threads)
            self.channel.start_consuming()
        finally:
            if self.connection.is_open:
                self.connection.close()

    def stop(self) -> None:
        """Stop consuming; callable from any thread. Unacked jobs are redelivered."""
        self.stopping = True
        connection = self.connection
        if connection is not None and connection.is_open:
            connection.add_callback_threadsafe(self._stop_consuming)

    def _stop_consuming(self) -> None:
        if self.channel is not None and self.channel.is_open:
            self.channel.stop_consuming()

    def run(self) -> None:
        try:
            while not self.stopping:
                try:
                    self.consume()
                except KeyboardInterrupt:
                    return
                except Exception as error:  # noqa: BLE001 - reconnect on any broker problem
                    if self.stopping:
                        return
                    log.warning("rabbitmq unavailable (%s), retrying in 5 s", error)
                    time.sleep(5)
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)


def run(settings: Settings, handlers: Mapping[str, JobHandler], ctx: JobContext) -> None:
    Consumer(settings, handlers, ctx).run()
