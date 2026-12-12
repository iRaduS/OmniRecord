"""Object storage: the external S3 service (RustFS, docs/INFRA.md §5), or a folder for tests.

Server-side calls use S3_ENDPOINT with path-style addressing. Keys stay lowercase: the RustFS
volume is case-insensitive.
"""

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from analyzer.config import Settings

NOT_FOUND = {"404", "NoSuchKey", "NotFound"}


@dataclass(frozen=True)
class ObjectInfo:
    size: int
    etag: str
    content_type: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


class Storage(Protocol):
    def head(self, key: str) -> ObjectInfo | None: ...
    def download(self, key: str, path: Path) -> None: ...
    def upload_file(
        self, path: Path, key: str, content_type: str, metadata: dict[str, str] | None = None
    ) -> None: ...
    def put_bytes(
        self, key: str, data: bytes, content_type: str, metadata: dict[str, str] | None = None
    ) -> None: ...
    def get_bytes(self, key: str) -> bytes | None: ...


def check_key(key: str) -> str:
    """Refuse keys the shared bucket can't hold safely."""
    if not key or key != key.lower() or key.startswith("/") or ".." in key.split("/"):
        raise ValueError(f"object key must be lowercase and relative: {key!r}")
    return key


class S3Storage:
    def __init__(self, settings: Settings):
        access_key, secret_key = settings.s3_credentials
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            region_name=settings.s3_region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(
                s3={"addressing_style": "path" if settings.s3_force_path_style else "auto"},
                retries={"max_attempts": 3, "mode": "standard"},
                connect_timeout=5,
                read_timeout=60,
            ),
        )

    def head(self, key: str) -> ObjectInfo | None:
        try:
            response = self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in NOT_FOUND:
                return None
            raise
        return ObjectInfo(
            size=int(response["ContentLength"]),
            etag=str(response.get("ETag", "")).strip('"'),
            content_type=response.get("ContentType"),
            metadata=dict(response.get("Metadata") or {}),
        )

    def download(self, key: str, path: Path) -> None:
        self.client.download_file(self.bucket, key, str(path))

    def upload_file(
        self, path: Path, key: str, content_type: str, metadata: dict[str, str] | None = None
    ) -> None:
        extra = {"ContentType": content_type, "Metadata": metadata or {}}
        self.client.upload_file(str(path), self.bucket, check_key(key), ExtraArgs=extra)

    def put_bytes(
        self, key: str, data: bytes, content_type: str, metadata: dict[str, str] | None = None
    ) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=check_key(key),
            Body=data,
            ContentType=content_type,
            Metadata=metadata or {},
        )

    def get_bytes(self, key: str) -> bytes | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in NOT_FOUND:
                return None
            raise
        return response["Body"].read()


class LocalStorage:
    """A folder standing in for the bucket (tests and the ingestion dev command)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / "objects" / key

    def _meta_path(self, key: str) -> Path:
        return self.root / "meta" / f"{key}.json"

    def head(self, key: str) -> ObjectInfo | None:
        path = self._path(key)
        if not path.is_file():
            return None
        meta = json.loads(self._meta_path(key).read_text()) if self._meta_path(key).exists() else {}
        return ObjectInfo(
            size=path.stat().st_size,
            etag=hashlib.md5(path.read_bytes()).hexdigest(),
            content_type=meta.get("contentType"),
            metadata=meta.get("metadata", {}),
        )

    def download(self, key: str, path: Path) -> None:
        if not self._path(key).is_file():
            raise FileNotFoundError(key)
        shutil.copyfile(self._path(key), path)

    def upload_file(
        self, path: Path, key: str, content_type: str, metadata: dict[str, str] | None = None
    ) -> None:
        self.put_bytes(key, Path(path).read_bytes(), content_type, metadata)

    def put_bytes(
        self, key: str, data: bytes, content_type: str, metadata: dict[str, str] | None = None
    ) -> None:
        target = self._path(check_key(key))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        meta = self._meta_path(key)
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({"contentType": content_type, "metadata": metadata or {}}))

    def get_bytes(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def keys(self) -> list[str]:
        base = self.root / "objects"
        return sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())
