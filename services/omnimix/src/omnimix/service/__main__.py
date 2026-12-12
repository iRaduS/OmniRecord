"""``python -m omnimix.service``: HTTP API + job runner + webhook sender in one process."""
from __future__ import annotations

import logging

from aiohttp import web

from omnimix.service import app as api
from omnimix.service.config import load
from omnimix.service.runner import Runner
from omnimix.service.store import Store
from omnimix.service.webhooks import Sender


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = load()
    store = Store(settings.root / "jobs.sqlite3", settings.model_version)
    requeued = store.requeue_running()
    if requeued:
        logging.getLogger("omnimix.service").info("re-queued after restart: %s", requeued)
    runner, sender = Runner(store, settings), Sender(store, settings.webhook_secret)
    runner.start()
    sender.start()

    async def shutdown(_: web.Application) -> None:
        runner.stop()
        sender.stopping.set()

    app = api.build(store, settings)
    app.on_shutdown.append(shutdown)
    web.run_app(app, host=settings.host, port=settings.port, access_log=None)


if __name__ == "__main__":
    main()
