"""Raw scraped data, kept in S3 under `ingestion/{requestId}/raw/` and nowhere else.

Raw data may hold fans' names, handles and comments. It stays in the bucket: it is never logged,
never put in a persona card, and never sent to a third party or an LLM.
"""

import json
import re
from pathlib import Path
from typing import Any
from uuid import UUID

from analyzer.storage import Storage

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*$")


def ingestion_prefix(request_id: UUID | str) -> str:
    return f"ingestion/{str(request_id).lower()}/"


class RawStore:
    """Where the scrapers save what they collected. Each save is uploaded at once, so a crash
    halfway still leaves the earlier pages in the bucket."""

    def __init__(self, storage: Storage, request_id: UUID | str):
        self._storage = storage
        self.prefix = f"{ingestion_prefix(request_id)}raw/"
        self._keys: list[str] = []

    def _key(self, name: str) -> str:
        if not _NAME.match(name):
            raise ValueError(
                f"raw name {name!r} must be lowercase letters, digits, '.', '_', '-' and '/'"
            )
        return self.prefix + name

    def save_bytes(self, name: str, data: bytes, content_type: str) -> str:
        """Save `data` as `raw/<name>` (say `youtube/comments-0001.json`). Returns the key."""
        key = self._key(name)
        self._storage.put_bytes(key, data, content_type)
        if key not in self._keys:
            self._keys.append(key)
        return key

    def save_json(self, name: str, data: Any) -> str:
        body = json.dumps(data, ensure_ascii=False, default=str).encode()
        return self.save_bytes(name, body, "application/json")

    def save_file(self, name: str, path: Path, content_type: str) -> str:
        return self.save_bytes(name, Path(path).read_bytes(), content_type)

    @property
    def keys(self) -> list[str]:
        """Every key saved during this run, in order."""
        return list(self._keys)
