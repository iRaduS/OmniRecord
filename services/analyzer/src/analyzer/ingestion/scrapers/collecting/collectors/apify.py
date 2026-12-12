"""Runs scraping tools on Apify and brings their results back. For the demo only (ADR-0010)."""

import logging
import time
from collections.abc import Sequence
from typing import Any

import httpx

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting.collectors.base import CollectorError, QuotaExceeded

log = logging.getLogger(__name__)

API_URL = "https://api.apify.com/v2"
WAIT_S = 60  # Apify answers as soon as the run ends, or after this long
RETRY_DELAYS_S = (1, 2, 4)
STORAGES = {
    "datasets": "defaultDatasetId",
    "key-value-stores": "defaultKeyValueStoreId",
    "request-queues": "defaultRequestQueueId",
}


class ApifyClient:
    """Every run has a spending limit, and its data is deleted from Apify once we have it."""

    def __init__(
        self, client: httpx.Client, token: str, *, max_usd_per_run: float, time_limit_s: float
    ) -> None:
        self._client = client
        self._token = token
        self._max_usd = max_usd_per_run
        self._time_limit_s = time_limit_s

    def run(self, tool: str, task: dict[str, Any], fields: Sequence[str]) -> list[dict[str, Any]]:
        """Run `tool` and return its rows. Only `fields` ever leave Apify; "owner.id" is the `id`
        inside `owner`."""
        limits = {"maxTotalChargeUsd": self._max_usd, "timeout": int(self._time_limit_s)}
        run = self._call("POST", f"acts/{tool}/runs", params=limits, json=task)["data"]
        give_up_at = time.monotonic() + self._time_limit_s + WAIT_S
        try:
            while run["status"] in ("READY", "RUNNING") and time.monotonic() < give_up_at:
                wait = {"waitForFinish": WAIT_S}
                run = self._call("GET", f"actor-runs/{run['id']}", params=wait)["data"]
            if run["status"] != "SUCCEEDED":
                status = run["status"].lower()
                raise CollectorError(f"Apify {tool}: {status}", reason=status, retryable=True)
            wanted = {"clean": "true", "fields": ",".join(fields)}
            if nested := sorted({name.split(".")[0] for name in fields if "." in name}):
                wanted["flatten"] = ",".join(nested)
            rows: list[dict[str, Any]] = self._call(
                "GET", f"datasets/{run['defaultDatasetId']}/items", params=wanted
            )
            log.info("Apify %s: %d rows", tool, len(rows))
            return rows
        finally:
            self._delete_data(run)

    def _delete_data(self, run: dict[str, Any]) -> None:
        """Apify would keep the comments, with usernames, for days."""
        for kind, key in STORAGES.items():
            if run.get(key):
                try:
                    self._call("DELETE", f"{kind}/{run[key]}")
                except CollectorError as error:
                    log.warning("the data of this run stays on Apify for now: %s", error)

    def _call(self, method: str, path: str, **options: Any) -> Any:
        # Starting a run twice would also pay twice, so that one is never repeated here.
        delays = (None,) if method == "POST" else (*RETRY_DELAYS_S, None)
        for delay in delays:
            try:
                response = self._client.request(
                    method,
                    f"{API_URL}/{path}",
                    headers={"Authorization": f"Bearer {self._token}"},
                    timeout=WAIT_S + 15,
                    **options,
                )
            except httpx.TransportError as exc:
                reason = type(exc).__name__
                error = CollectorError(f"Apify: {reason}", reason=reason, retryable=True)
            else:
                if response.is_success:
                    return response.json() if response.content else None
                error = _to_error(response)
            if delay is None or not error.retryable:
                raise error
            time.sleep(delay)
        raise AssertionError("unreachable: the last attempt returns or raises")


def explain(error: CollectorError, platform: str, label: str) -> IngestionError:
    """What the organizer reads when a platform read through Apify gives us nothing."""
    if isinstance(error, QuotaExceeded):
        return IngestionError(
            "scraper_credit_used", f"The credit for reading {label} is used up (Apify)."
        )
    if error.retryable:
        return IngestionError(
            f"{platform}_unavailable",
            f"{label} can't be read right now. Try again.",
            retryable=True,
        )
    return IngestionError(
        f"{platform}_refused", f"Reading {label} was refused ({error.reason}). Check APIFY_TOKEN."
    )


def _to_error(response: httpx.Response) -> CollectorError:
    try:
        reason = str(response.json()["error"]["type"])
    except (ValueError, KeyError, TypeError):
        reason = f"http_{response.status_code}"
    message = f"Apify: HTTP {response.status_code} ({reason})"
    if response.status_code == 402 or "usage" in reason:  # the plan's credit is used up
        return QuotaExceeded(message, reason=reason)
    retryable = response.status_code == 429 or response.status_code >= 500
    return CollectorError(message, reason=reason, retryable=retryable)
