"""Mock REST API for session telemetry (Unit 1, Session 3).

Run it with::

    uv run uvicorn novacart.api_server:app --host 127.0.0.1 --port 8077

Endpoints
---------
``GET /health``                       service heartbeat
``GET /api/v1/sessions``              paginated session list (limit / offset / segment)
``GET /api/v1/sessions/{session_id}`` single session
``GET /api/v1/customers/{id}/sessions`` sessions for one customer

The payload is nested JSON on purpose: ``customer`` and ``device`` are objects
and ``events`` is an array, so the client must use ``pd.json_normalize``.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from .config import PROJECT_ROOT

_STATE: dict[str, list[dict]] = {"sessions": []}


def _sessions_path() -> Path:
    override = os.environ.get("NOVACART_SESSIONS_PATH")
    if override:
        return Path(override)
    return PROJECT_ROOT / "data" / "raw" / "web_sessions.json"


def _load_sessions() -> list[dict]:
    path = _sessions_path()
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _STATE["sessions"] = _load_sessions()
    yield
    _STATE["sessions"] = []


app = FastAPI(
    title="NovaCart Session API",
    version="1.0.0",
    description="Synthetic browsing-session telemetry for the NovaCart capstone.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Liveness probe used by the ingestion client before paging."""
    return {"status": "ok", "sessions": len(_STATE["sessions"])}


@app.get("/api/v1/sessions")
def list_sessions(
    limit: int = Query(100, ge=1, le=5000, description="Page size"),
    offset: int = Query(0, ge=0, description="Number of records to skip"),
    segment: str | None = Query(None, description="Filter by loyalty segment"),
) -> dict:
    """Return one page of sessions plus the total count."""
    records = _STATE["sessions"]
    if segment:
        records = [r for r in records if r.get("customer", {}).get("segment") == segment]
    page = records[offset : offset + limit]
    return {
        "count": len(records),
        "limit": limit,
        "offset": offset,
        "data": page,
    }


@app.get("/api/v1/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    for record in _STATE["sessions"]:
        if record.get("session_id") == session_id:
            return record
    raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.get("/api/v1/customers/{customer_id}/sessions")
def customer_sessions(customer_id: str) -> dict:
    records = [r for r in _STATE["sessions"] if r.get("customer", {}).get("customer_id") == customer_id]
    if not records:
        raise HTTPException(status_code=404, detail=f"No sessions for customer {customer_id}")
    return {"count": len(records), "data": records}
