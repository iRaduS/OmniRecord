"""HTTP API of the OmniMix-1 service (OmniRecord contract v0.1): submit, status, cancel, health."""
from __future__ import annotations

import hmac

from aiohttp import web
from pydantic import ValidationError

from omnimix.service.config import Settings
from omnimix.service.contract import SUPPORTED_ASPECTS, JobRequest, describe, error, fingerprint
from omnimix.service.store import Store

STORE = web.AppKey("store", Store)
SETTINGS = web.AppKey("settings", Settings)


def _json(status: int, body: dict) -> web.Response:
    return web.json_response(body, status=status)


@web.middleware
async def auth(request: web.Request, handler):
    if request.path.startswith("/v1/"):
        expected = f"Bearer {request.app[SETTINGS].api_key}"
        if not hmac.compare_digest(request.headers.get("Authorization", ""), expected):
            return _json(401, error("unauthorized", "Missing or wrong API key."))
    return await handler(request)


async def submit(request: web.Request) -> web.Response:
    try:
        req = JobRequest.model_validate(await request.json())
    except ValidationError as e:
        return _json(400, error("invalid_request", describe(e)))
    except ValueError:
        return _json(400, error("invalid_request", "The body is not valid JSON."))
    if req.output.aspect not in SUPPORTED_ASPECTS:
        return _json(400, error("unsupported_aspect", f"OmniMix-1 renders {', '.join(SUPPORTED_ASPECTS)} only."))
    status, body = request.app[STORE].submit(req, fingerprint(req), request.app[SETTINGS].max_queue)
    return _json(status, body)


async def status(request: web.Request) -> web.Response:
    view = request.app[STORE].view(request.match_info["job_id"])
    return _json(200, view) if view else _json(404, error("not_found", "Unknown jobId."))


async def cancel(request: web.Request) -> web.Response:
    state = request.app[STORE].cancel(request.match_info["job_id"])
    if state is None:
        return _json(404, error("not_found", "Unknown jobId."))
    return _json(202, {"jobId": request.match_info["job_id"], "status": state})


async def health(request: web.Request) -> web.Response:
    s = request.app[SETTINGS]
    return _json(200, {"status": "ok", "service": "omnimix-1", "modelVersion": s.model_version,
                       "queue": request.app[STORE].queue_depth(), "gpus": s.gpus})


def build(store: Store, settings: Settings) -> web.Application:
    app = web.Application(middlewares=[auth], client_max_size=4 * 1024 * 1024)
    app[STORE], app[SETTINGS] = store, settings
    app.router.add_get("/health", health)
    app.router.add_post("/v1/jobs", submit)
    app.router.add_get("/v1/jobs/{job_id}", status)
    app.router.add_post("/v1/jobs/{job_id}/cancel", cancel)
    return app
