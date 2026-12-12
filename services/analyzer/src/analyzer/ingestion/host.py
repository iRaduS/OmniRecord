"""The ingestion host: runs the configured persona builder and turns its output into a result.

    ingest(request, raw, impl) -> IngestionReady | IngestionFailed

The builder is `build_personas(request, raw) -> PersonaSet`, from `stub.py` (INGESTION_IMPL=stub,
the default) or from `scrapers/pipeline.py` (INGESTION_IMPL=scrapers). The host checks what it
returns against the contract, renormalizes weights, trims to `personaCount` and runs the privacy
check, so a builder can't publish a malformed or identifying persona set.
"""

import logging
from collections.abc import Callable
from typing import Literal

from pydantic import ValidationError

from analyzer.ingestion import privacy
from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.models import IngestionFailed, IngestionReady, IngestionRequest, PersonaSet
from analyzer.ingestion.raw import RawStore

log = logging.getLogger("analyzer.ingestion")

Impl = Literal["stub", "scrapers"]
Builder = Callable[[IngestionRequest, RawStore], PersonaSet]


def load_builder(impl: Impl) -> Builder:
    if impl == "stub":
        from analyzer.ingestion.stub import build_personas
    else:
        from analyzer.ingestion.scrapers.pipeline import build_personas
    return build_personas


def describe_validation_error(error: ValidationError) -> str:
    """Field paths and rules only. Never the offending values, which may quote a fan."""
    problems = []
    for item in error.errors(include_input=False, include_url=False)[:8]:
        path = ".".join(str(part) for part in item["loc"]) or "(root)"
        problems.append(f"{path}: {item['msg']}")
    return "; ".join(problems)


def _normalize(persona_set: PersonaSet, persona_count: int) -> PersonaSet:
    """Keep the `persona_count` heaviest personas and make the weights sum to 1. Pure."""
    personas = sorted(persona_set.personas, key=lambda p: p.weight, reverse=True)[:persona_count]
    total = sum(p.weight for p in personas)
    weights = (
        [p.weight / total for p in personas] if total > 0 else [1 / len(personas)] * len(personas)
    )
    rounded = [round(w, 4) for w in weights]
    return persona_set.model_copy(
        update={
            "personas": [
                p.model_copy(update={"weight": w}) for p, w in zip(personas, rounded, strict=True)
            ]
        }
    )


def _own_handles(request: IngestionRequest) -> list[str]:
    """The artist's own handles, which cards may mention: `@artist` or a profile URL's last part."""
    values = [v for v in request.artist.handles.model_dump().values() if v]
    return [v.rstrip("/").rsplit("/", 1)[-1].lstrip("@") for v in values]


def ingest(
    request: IngestionRequest, raw: RawStore, impl: Impl, *, builder: Builder | None = None
) -> IngestionReady | IngestionFailed:
    """Build the persona set for one request. Returns `failed` for problems a retry won't fix;
    raises IngestionError(retryable=True) and unexpected errors so the job is retried."""
    build = builder or load_builder(impl)

    def failed(code: str, message: str) -> IngestionFailed:
        log.warning("ingestion failed: %s", code)
        return IngestionFailed(
            request_id=request.request_id, code=code, message=message, retryable=False
        )

    try:
        output = build(request, raw)
    except IngestionError as error:
        if error.retryable:
            raise
        return failed(error.code, error.message)
    except NotImplementedError:
        return failed(
            "not_implemented",
            "The persona scrapers are not in place yet. Set INGESTION_IMPL=stub to use stand-ins.",
        )

    try:
        data = output.to_wire() if isinstance(output, PersonaSet) else output
        persona_set = PersonaSet.from_wire(data)
    except ValidationError as error:
        return failed(
            "invalid_personas",
            f"The scrapers returned an invalid persona set: {describe_validation_error(error)}",
        )

    if len(persona_set.personas) > request.persona_count:
        log.info(
            "keeping the %d heaviest of %d personas",
            request.persona_count,
            len(persona_set.personas),
        )
    persona_set = _normalize(persona_set, request.persona_count)

    problems = privacy.find_problems(persona_set, _own_handles(request))
    if problems:
        return failed(
            "privacy_check_failed",
            "Persona cards must describe segments, not people: " + "; ".join(problems[:8]),
        )

    log.info("built %d personas with %s", len(persona_set.personas), impl)
    return IngestionReady(
        request_id=request.request_id,
        source=impl,
        raw_keys=raw.keys,
        fanbase=persona_set.fanbase,
        personas=persona_set.personas,
    )
