import logging

from analyzer.config import Settings
from analyzer.worker import run


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]  # values come from the environment
    logging.basicConfig(
        level=settings.log_level.upper(),
        format='{"time":"%(asctime)s","level":"%(levelname)s","service":"analyzer","msg":"%(message)s"}',
    )
    run(settings)


if __name__ == "__main__":
    main()
