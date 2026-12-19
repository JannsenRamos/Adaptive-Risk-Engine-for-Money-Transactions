"""python -m api: serve on this machine only (127.0.0.1)."""

import argparse

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--reload", action="store_true", help="dev: restart on code changes")
a = ap.parse_args()
uvicorn.run("api.main:app", host="127.0.0.1", port=a.port, reload=a.reload)
