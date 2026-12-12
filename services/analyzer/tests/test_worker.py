import json
import queue
import threading
import time
import uuid
from types import SimpleNamespace

import pika
import pytest

from analyzer.config import Settings
from analyzer.envelope import JobEnvelope
from analyzer.jobs import JobContext, JobHandler, NonRetryableJobError
from analyzer.topology import EXCHANGE_DLX, EXCHANGE_EVENTS, EXCHANGE_RETRY
from analyzer.wire import WireModel
from analyzer.worker import Consumer, Exchanges, process
from tests.conftest import envelope


class Done(WireModel):
    status: str = "done"
    value: int = 1


class Failed(WireModel):
    status: str = "failed"
    code: str
    message: str
    retryable: bool


class Rejected(WireModel):
    status: str = "rejected"
    reason: str


def failed(_env: JobEnvelope, code: str, message: str, retryable: bool) -> Failed:
    return Failed(code=code, message=message, retryable=retryable)


def body_of(env: JobEnvelope) -> bytes:
    return json.dumps(env.model_dump(mode="json", by_alias=True)).encode()


def run(handler, env: JobEnvelope, ctx: JobContext):
    return process(env.type, body_of(env), {env.type: JobHandler(handler, failed)}, ctx)


# -- outcomes (pure apart from the handler) ----------------------------------------------------


def test_success_publishes_one_result_with_the_job_ids(ctx):
    env = envelope("media.probe", {})
    [publish] = run(lambda *_: Done(), env, ctx)
    assert (publish.exchange, publish.routing_key) == (
        EXCHANGE_EVENTS,
        "results.analyzer.media.probe",
    )
    message = json.loads(publish.body)
    assert message["jobId"] == str(env.job_id)
    assert message["correlationId"] == env.correlation_id
    assert message["attempt"] == 1 and message["type"] == "media.probe"
    assert message["result"] == {"status": "done", "value": 1}
    assert message["occurredAt"].endswith("Z") or "+00:00" in message["occurredAt"]


def test_transient_failure_retries_with_the_next_attempt(ctx):
    env = envelope("media.probe", {"x": 1}, attempt=2)

    def flaky(*_):
        raise ConnectionError("S3 unreachable")

    [publish] = run(flaky, env, ctx)
    assert (publish.exchange, publish.routing_key) == (EXCHANGE_RETRY, "media.probe.60000")
    retried = json.loads(publish.body)
    assert retried["attempt"] == 3 and retried["jobId"] == str(env.job_id)
    assert retried["payload"] == {"x": 1}


def test_exhausted_retries_publish_a_failure_and_dead_letter(ctx):
    env = envelope("media.probe", {}, attempt=5)

    def flaky(*_):
        raise ConnectionError("S3 unreachable")

    result, dead = run(flaky, env, ctx)
    assert json.loads(result.body)["result"] == {
        "status": "failed",
        "code": "retries_exhausted",
        "message": "S3 unreachable",
        "retryable": True,
    }
    assert (dead.exchange, dead.routing_key) == (EXCHANGE_DLX, "media.probe")
    assert dead.body == body_of(env)
    assert dead.headers["x-error"] == "S3 unreachable"


def test_non_retryable_error_publishes_its_result_and_dead_letters(ctx):
    env = envelope("media.probe", {})
    rejected = Rejected(reason="unreadable")

    def corrupt(*_):
        raise NonRetryableJobError("moov atom not found", code="unreadable", result=rejected)

    result, dead = run(corrupt, env, ctx)
    assert json.loads(result.body)["result"]["reason"] == "unreadable"
    assert dead.exchange == EXCHANGE_DLX


def test_non_retryable_error_without_result_uses_the_failure_builder(ctx):
    env = envelope("media.probe", {})

    def bad(*_):
        raise NonRetryableJobError("storageKey missing", code="invalid_payload")

    result, _dead = run(bad, env, ctx)
    assert json.loads(result.body)["result"]["code"] == "invalid_payload"


def test_bad_envelopes_and_strays_go_straight_to_the_dlq(ctx):
    [dead] = process("media.probe", b"{not json", {}, ctx)
    assert (dead.exchange, dead.routing_key) == (EXCHANGE_DLX, "media.probe")
    stray = envelope("swarm.evaluate", {})
    [dead] = process("media.probe", body_of(stray), {"media.probe": JobHandler(Done)}, ctx)
    assert (
        dead.exchange == EXCHANGE_DLX
        and "arrived on the media.probe queue" in dead.headers["x-error"]
    )


def test_job_types_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANALYZER_JOB_TYPES", " candidate.analyze ,candidate.analyze")
    settings = Settings(rabbitmq_url="amqp://x", _env_file=None)  # type: ignore[call-arg]
    assert settings.job_types == ("candidate.analyze",)
    monkeypatch.setenv("ANALYZER_JOB_TYPES", "media.probe,swarm.evaluate")
    with pytest.raises(ValueError, match="unknown: swarm.evaluate"):
        Settings(rabbitmq_url="amqp://x", _env_file=None)  # type: ignore[call-arg]


# -- the threaded long-job path, with a stand-in for pika --------------------------------------


class FakeConnection:
    """Collects add_callback_threadsafe callbacks for the test's I/O loop to run."""

    def __init__(self):
        self.callbacks: queue.Queue = queue.Queue()

    def add_callback_threadsafe(self, callback):
        self.callbacks.put(callback)


class FakeChannel:
    is_open = True

    def __init__(self, connection: FakeConnection):
        self.connection = connection
        self.events: list[tuple[str, int]] = []

    def basic_publish(self, exchange, routing_key, body, properties):
        self.events.append(("publish", threading.get_ident()))

    def basic_ack(self, delivery_tag):
        self.events.append(("ack", threading.get_ident()))


def test_long_job_runs_off_the_io_thread_and_acks_on_it(ctx):
    io_thread = threading.get_ident()
    handler_threads: list[int] = []

    def long_job(*_):
        handler_threads.append(threading.get_ident())
        time.sleep(0.5)
        return Done()

    consumer = Consumer(ctx.settings, {"media.probe": JobHandler(long_job)}, ctx)
    connection = FakeConnection()
    channel = FakeChannel(connection)
    env = envelope("media.probe", {})
    consumer.on_message(channel, SimpleNamespace(delivery_tag=7), None, body_of(env), "media.probe")

    # The I/O loop: it must keep turning (heartbeats) while the job runs.
    ticks = 0
    deadline = time.monotonic() + 5
    while ("ack", io_thread) not in channel.events and time.monotonic() < deadline:
        try:
            connection.callbacks.get(timeout=0.01)()
        except queue.Empty:
            ticks += 1

    assert handler_threads and handler_threads[0] != io_thread
    assert ticks >= 20, "the I/O loop was blocked while the job ran"
    assert channel.events == [("publish", io_thread), ("ack", io_thread)]
    consumer.executor.shutdown(wait=True)


def test_finish_skips_the_ack_when_the_channel_closed(ctx):
    consumer = Consumer(ctx.settings, {}, ctx)
    channel = FakeChannel(FakeConnection())
    channel.is_open = False
    consumer._finish(channel, 1, [])
    assert channel.events == []


# -- the same against a real broker, if one is running -----------------------------------------


def _broker_url() -> str | None:
    try:
        url = Settings().rabbitmq_url  # type: ignore[call-arg]  # repo-root .env
        pika.BlockingConnection(pika.URLParameters(url)).close()
        return url
    except Exception:  # noqa: BLE001 - no broker here (CI): skip
        return None


@pytest.mark.skipif(_broker_url() is None, reason="no RabbitMQ reachable via RABBITMQ_URL")
def test_heartbeats_survive_a_job_longer_than_the_heartbeat_timeout(ctx):
    """heartbeat=1 s: a job that blocked the I/O thread for 4 s would lose the connection."""
    url = _broker_url()
    assert url is not None
    tag = uuid.uuid4().hex[:8]
    names = Exchanges(events=f"test.events.{tag}", retry=f"test.retry.{tag}", dlx=f"test.dlx.{tag}")
    jobs, results = f"test.jobs.{tag}", f"test.results.{tag}"
    admin = pika.BlockingConnection(pika.URLParameters(url))
    ch = admin.channel()
    for exchange in (names.events, names.retry, names.dlx):
        ch.exchange_declare(exchange, "topic")
    # RabbitMQ 4 refuses transient shared queues; x-expires cleans up after a crashed run.
    ch.queue_declare(jobs, durable=True, arguments={"x-expires": 60_000})
    ch.queue_declare(results, durable=True, arguments={"x-expires": 60_000})
    ch.queue_bind(results, names.events, "results.#")

    def slow(*_):
        time.sleep(4)
        return Done()

    sep = "&" if "?" in url else "?"
    settings = ctx.settings.model_copy(update={"rabbitmq_url": f"{url}{sep}heartbeat=1"})
    consumer = Consumer(
        settings,
        {"media.probe": JobHandler(slow)},
        ctx,
        queues={"media.probe": jobs},
        exchanges=names,
    )
    errors: list[BaseException] = []

    def consume():
        try:
            consumer.consume()
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    try:
        env = envelope("media.probe", {})
        ch.basic_publish("", jobs, body_of(env))
        message = None
        deadline = time.monotonic() + 20
        while message is None and time.monotonic() < deadline:
            _method, _props, message = ch.basic_get(results, auto_ack=True)
            if message is None:
                admin.sleep(0.2)
        assert message is not None, f"no result; consumer errors: {errors}"
        assert json.loads(message)["jobId"] == str(env.job_id)
        assert not errors and thread.is_alive()
        assert ch.queue_declare(jobs, passive=True).method.message_count == 0
    finally:
        consumer.stop()
        thread.join(timeout=10)
        ch.queue_delete(jobs)
        ch.queue_delete(results)
        for exchange in (names.events, names.retry, names.dlx):
            ch.exchange_delete(exchange)
        admin.close()
        consumer.executor.shutdown(wait=True)
