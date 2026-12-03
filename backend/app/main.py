"""FastAPI application: REST API + WebSockets + the built React dashboard.

Run with:  python run.py   (from the repository root)
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import BACKEND_DIR, settings
from .core import build_context
from .services import llm
from .services.kiosk import KioskRegistry
from .services.people import run_retention
from .services.video_index import SceneDescriber, VideoIndexer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"


def _retention_loop(app: FastAPI, stop: threading.Event) -> None:
    while not stop.wait(3600):
        try:
            result = run_retention(app.state.ctx)
            if any(result.values()):
                app.state.ctx.reload_gallery()
        except Exception:
            log.exception("retention job failed")


def create_app(load_engine: bool = True, start_workers: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx = build_context(settings, load_engine=load_engine)
        ctx.hub.bind_loop(asyncio.get_running_loop())
        app.state.ctx = ctx
        app.state.kiosks = KioskRegistry()
        app.state.indexer = VideoIndexer(ctx, SceneDescriber() if llm.claude_configured() else None)
        stop = threading.Event()
        if start_workers:
            run_retention(ctx)
            ctx.reload_gallery()
            app.state.indexer.start()
            threading.Thread(target=_retention_loop, args=(app, stop), daemon=True).start()
        log.info(
            "ready: %d people, %d face samples, face engine %s, receptionist: %s",
            ctx.gallery.people_count(), len(ctx.gallery), "loaded" if ctx.engine else "MISSING",
            f"{llm.describe()['label']} {llm.model_name()}" if llm.provider() else "offline scripted mode",
        )
        yield
        stop.set()
        app.state.indexer.stop()
        ctx.db.close()

    app = FastAPI(title="AI Person Identification & Front Desk", version="2.0.0", lifespan=lifespan)

    from .routes import api, ws

    app.include_router(api.router, prefix="/api")
    app.include_router(ws.router)

    settings.media_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=settings.media_dir), name="media")

    @app.exception_handler(RuntimeError)
    async def runtime_error(_, exc: RuntimeError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    if FRONTEND_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            f = FRONTEND_DIST / path
            if path and f.is_file() and FRONTEND_DIST.resolve() in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(FRONTEND_DIST / "index.html")
    else:

        @app.get("/", include_in_schema=False)
        async def no_ui():
            return JSONResponse({"message": "API is running. Build the dashboard with `npm run build` in frontend/, or run the Vite dev server.", "docs": "/docs"})

    return app


app = create_app()
