import signal

from analyzer.config import Settings
from analyzer.handlers import HANDLERS
from analyzer.jobs import JobContext
from analyzer.logs import setup_logging
from analyzer.storage import S3Storage
from analyzer.worker import run


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]  # values come from the environment
    setup_logging(settings.log_level)
    # docker stop sends SIGTERM: leave like Ctrl-C. Unacked jobs are redelivered.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run(settings, HANDLERS, JobContext(settings=settings, storage=S3Storage(settings)))


if __name__ == "__main__":
    main()
