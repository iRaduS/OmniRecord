"""Run a persona builder locally, without RabbitMQ or S3.

    uv run python -m analyzer.ingestion --artist "Artist Name" \
        --youtube @artist --instagram artist --tiktok @artist --impl scrapers --count 5

Raw data goes to a local folder (default .ingestion-runs/<requestId>/), the result is printed as
the JSON the API will receive, and the exit code is 0 only for a ready result.
"""

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

from analyzer.ingestion.host import ingest
from analyzer.ingestion.models import IngestionReady, IngestionRequest
from analyzer.ingestion.raw import RawStore
from analyzer.logs import setup_logging
from analyzer.storage import LocalStorage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analyzer.ingestion", description=__doc__)
    parser.add_argument("--artist", required=True)
    parser.add_argument("--youtube")
    parser.add_argument("--instagram")
    parser.add_argument("--tiktok")
    parser.add_argument("--spotify")
    parser.add_argument("--count", type=int, default=5, help="personaCount, 1-12")
    parser.add_argument("--language", default="en")
    parser.add_argument("--city")
    parser.add_argument("--impl", choices=["stub", "scrapers"], default="stub")
    parser.add_argument("--out", type=Path, default=Path(".ingestion-runs"))
    args = parser.parse_args(argv)
    setup_logging("INFO")

    request_id = uuid.uuid4()
    handles = {
        k: getattr(args, k)
        for k in ("youtube", "instagram", "tiktok", "spotify")
        if getattr(args, k)
    }
    request = IngestionRequest(
        request_id=request_id,
        event={"id": uuid.uuid4(), "title": "Local run", "city": args.city},
        artist={"name": args.artist, "handles": handles},
        persona_count=args.count,
        language=args.language,
    )
    storage = LocalStorage(args.out / str(request_id))
    result = ingest(request, RawStore(storage, request_id), args.impl)
    print(json.dumps(result.to_wire(), indent=2, ensure_ascii=False))
    logging.getLogger("analyzer.ingestion").info("raw data in %s", storage.root / "objects")
    return 0 if isinstance(result, IngestionReady) else 1


if __name__ == "__main__":
    sys.exit(main())
