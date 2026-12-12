"""Profile people that were already collected, to check the AI's answers against your own.

    uv run python -m analyzer.ingestion.scrapers.audience collected.json --people 100 \
        --reviews reviews.json --check check.csv

Prints the profile as JSON. The reviews and the CSV hold what fans wrote or how they were read:
keep them out of git. Exit code: 0 done, 1 partial, 2 bad input or the AI isn't available.
"""

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.audience.backends import BackendError, create_backend
from analyzer.ingestion.scrapers.audience.fan_types import load_fan_types
from analyzer.ingestion.scrapers.audience.run import is_same_review, pick_people, profile
from analyzer.ingestion.scrapers.audience.schema import Evidence, Fan, Reviews
from analyzer.ingestion.scrapers.settings import load_settings
from analyzer.logs import setup_logging


def write_check_sheet(path: Path, people: Sequence[Fan], reviews: Reviews) -> None:
    """What each person wrote and what the AI answered, with a column for your own answer."""
    answers = {review.person: review for review in reviews.people}
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        sheet = csv.writer(file)
        sheet.writerow(["person", "comments", "your types (first)", "AI types", "AI: why no type"])
        for number, fan in enumerate(people, start=1):
            answer = answers.get(fan.key)
            types = ", ".join(f.type for f in answer.types) if answer else "not reviewed"
            # The bullet also keeps spreadsheets from running "=..." as a formula.
            comments = "\n".join(f"• {' '.join(c.text.split())}" for c in fan.comments)
            why = (answer and answer.no_type_reason) or ""
            sheet.writerow([number, comments, "", types, why])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m analyzer.ingestion.scrapers.audience", description=__doc__
    )
    parser.add_argument("input", type=Path, help="raw/youtube/collected.json of an ingestion run")
    parser.add_argument("--people", type=int, help="how many to review; default REVIEW_PEOPLE")
    parser.add_argument("--language", default="en")
    parser.add_argument("--reviews", type=Path, default=Path("reviews.json"))
    parser.add_argument("--check", type=Path, help="also write a CSV to compare with your answers")
    args = parser.parse_args(argv)
    setup_logging("INFO")

    last: list[Reviews] = []

    def save(reviews: Reviews) -> None:
        args.reviews.write_text(reviews.model_dump_json(indent=1), encoding="utf-8")
        last[:] = [reviews]

    try:
        settings = load_settings()
        if args.people is not None:
            settings = settings.model_copy(update={"review_people": args.people})
        evidence = Evidence.model_validate_json(args.input.read_bytes())
        backend = create_backend(settings)
        reviews = None
        if args.reviews.exists():
            reviews = Reviews.model_validate_json(args.reviews.read_bytes())
            if not is_same_review(reviews, evidence, backend, load_fan_types()):
                print(
                    f"{args.reviews} holds answers for another artist, AI or version of the types."
                    " Choose another file with --reviews",
                    file=sys.stderr,
                )
                return 2
        result = profile(
            evidence, backend, settings, language=args.language, reviews=reviews, save=save
        )
    except (OSError, ValidationError, IngestionError, BackendError) as error:
        print(error, file=sys.stderr)
        return 2
    if args.check:
        write_check_sheet(args.check, pick_people(evidence, settings.review_people), last[0])
    print(result.model_dump_json(indent=2))
    return 0 if result.status == "done" else 1


if __name__ == "__main__":
    logging.captureWarnings(True)
    sys.exit(main())
