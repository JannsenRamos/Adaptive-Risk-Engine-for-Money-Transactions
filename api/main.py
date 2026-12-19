"""
api/main.py
───────────
FastAPI app: JSON under /api, and the built React app (dashboard/dist) at /
when it exists. Run locally with

    python -m api              # http://127.0.0.1:8000, docs at /docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import decide, meta, policy, scenario
from api.state import State

DIST = Path(__file__).resolve().parent.parent / "dashboard" / "dist"


def create_app(state: State | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.save = state or State()
        yield

    app = FastAPI(
        title="SAVE decision engine",
        version="1.0",
        description="Chooses approve, step-up or block for each transaction by "
                    "weighing expected fraud loss against the cost of friction.",
        lifespan=lifespan,
    )
    api = APIRouter(prefix="/api")
    for r in (meta.router, policy.router, decide.router, scenario.router):
        api.include_router(r)
    app.include_router(api)

    if DIST.exists():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            # Client-side routes all serve index.html; unknown API paths stay 404
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "Not Found")
            f = (DIST / path).resolve()
            inside = f.is_relative_to(DIST.resolve())
            return FileResponse(f if path and inside and f.is_file() else DIST / "index.html")

    return app


app = create_app()
