"""Settings of the OmniRecord-facing HTTP service, from the environment (``service/service.env``)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from omnimix.pipeline.common import PROJ


@dataclass(frozen=True)
class Settings:
    api_key: str
    webhook_secret: str
    host: str
    port: int
    root: Path
    gpus: List[int]
    model_version: str
    max_queue: int
    bridge_res: int
    bridge_steps: int


def load() -> Settings:
    """Read and check the settings; secrets must be at least 16 characters."""
    key = os.environ.get("OMNIMIX_API_KEY", "")
    secret = os.environ.get("OMNIMIX_WEBHOOK_SECRET", "")
    if len(key) < 16 or len(secret) < 16:
        raise SystemExit("OMNIMIX_API_KEY and OMNIMIX_WEBHOOK_SECRET must be set (>= 16 characters)")
    gpus = os.environ.get("OMNIMIX_GPUS", "0,1,2,3,4,5,6,7")
    return Settings(
        api_key=key,
        webhook_secret=secret,
        host=os.environ.get("OMNIMIX_HOST", "127.0.0.1"),
        port=int(os.environ.get("OMNIMIX_PORT", "8090")),
        root=Path(os.environ.get("OMNIMIX_SERVICE_ROOT", str(PROJ / "service"))),
        gpus=[int(g) for g in gpus.split(",") if g.strip()],
        model_version=os.environ.get("OMNIMIX_MODEL_VERSION", "omnimix-1@2026-12-12"),
        max_queue=int(os.environ.get("OMNIMIX_MAX_QUEUE", "4")),
        bridge_res=int(os.environ.get("OMNIMIX_BRIDGE_RES", "704")),
        bridge_steps=int(os.environ.get("OMNIMIX_BRIDGE_STEPS", "30")),
    )
