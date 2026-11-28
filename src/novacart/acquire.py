"""Data acquisition (Unit 1, Sessions 1-4).

Three acquisition paths are demonstrated on purpose, because real projects use
all three at once:

* **Files** - CSV exports from the storefront and CRM.
* **REST API** - a FastAPI mock service that returns nested JSON sessions.
* **SQL** - a SQLite warehouse queried with SQLAlchemy.

The API client validates the status code, pages through results with query
parameters, retries transient failures, and falls back to the local JSON dump
when the service is not running (so the pipeline stays reproducible offline).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sqlalchemy import create_engine, text

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


class AcquisitionError(RuntimeError):
    """Raised when a source cannot be read after all retries."""


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def load_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise AcquisitionError(f"CSV not found: {path}")
    frame = pd.read_csv(path, **kwargs)
    LOGGER.info("loaded %-22s %6d rows x %d cols", path.name, *frame.shape)
    return frame


def load_raw_sources(cfg: Config | None = None) -> dict[str, pd.DataFrame]:
    """Load every file-based raw source."""
    cfg = cfg or load_config()
    raw = cfg.path("raw")
    tables = {
        "customers": load_csv(raw / "customers.csv", dtype={"customer_id": "string"}),
        "orders": load_csv(raw / "orders.csv", dtype={"customer_id": "string"}),
        "products": load_csv(raw / "products.csv"),
        "support_tickets": load_csv(raw / "support_tickets.csv", dtype={"customer_id": "string"}),
    }
    return tables


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------
def fetch_json(url: str, params: dict[str, Any] | None = None, timeout: int = 10, retries: int = 3) -> Any:
    """GET a JSON document with status-code checks and exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            if response.status_code < 500:  # 4xx will not fix itself
                raise AcquisitionError(f"HTTP {response.status_code} from {url}")
            last_error = AcquisitionError(f"HTTP {response.status_code} from {url}")
        except requests.RequestException as error:
            last_error = error
        if attempt < retries:
            wait = 0.5 * 2 ** (attempt - 1)
            LOGGER.warning("request failed (attempt %d/%d): %s - retrying in %.1fs", attempt, retries, last_error, wait)
            time.sleep(wait)
    raise AcquisitionError(f"Could not fetch {url}: {last_error}")


def fetch_sessions_api(
    base_url: str,
    endpoint: str = "/api/v1/sessions",
    page_size: int = 2000,
    timeout: int = 10,
) -> list[dict]:
    """Page through the sessions endpoint until a short page is returned."""
    records: list[dict] = []
    offset = 0
    while True:
        payload = fetch_json(
            f"{base_url.rstrip('/')}{endpoint}",
            params={"limit": page_size, "offset": offset},
            timeout=timeout,
        )
        if isinstance(payload, dict):
            page = payload.get("data", [])
            total = payload.get("count")
        else:
            page, total = payload, None
        records.extend(page)
        LOGGER.info("fetched page offset=%-6d rows=%-5d cumulative=%d", offset, len(page), len(records))
        if len(page) < page_size or (total is not None and len(records) >= total):
            break
        offset += page_size
    if not records:
        raise AcquisitionError("API returned no session records")
    return records


def load_sessions_local(cfg: Config | None = None) -> list[dict]:
    cfg = cfg or load_config()
    path = cfg.path("raw") / "web_sessions.json"
    if not path.exists():
        raise AcquisitionError(f"Local session dump missing: {path}")
    LOGGER.info("loaded %s from disk (%.1f MB)", path.name, path.stat().st_size / 1024**2)
    return json.loads(path.read_text(encoding="utf-8"))


def acquire_sessions(cfg: Config | None = None, prefer_api: bool = True) -> tuple[list[dict], str]:
    """Fetch sessions from the mock API, falling back to the local dump.

    Returns ``(records, source)`` where source is ``"api"`` or ``"file"``.
    """
    cfg = cfg or load_config()
    host = cfg.get("api.host", "127.0.0.1")
    port = int(cfg.get("api.port", 8077))
    endpoint = cfg.get("api.sessions_endpoint", "/api/v1/sessions")
    allow_fallback = bool(cfg.get("api.allow_fallback", True))

    if prefer_api:
        try:
            records = fetch_sessions_api(f"http://{host}:{port}", endpoint)
            LOGGER.info("API ingestion succeeded: %d sessions", len(records))
            return records, "api"
        except AcquisitionError as error:
            if not allow_fallback:
                raise
            LOGGER.warning("API unavailable (%s); falling back to local JSON", error)

    return load_sessions_local(cfg), "file"


def flatten_sessions(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise nested session JSON into two tidy frames.

    ``json_normalize`` turns ``customer.customer_id`` and ``device.type`` into
    flat columns; the ``events`` array is exploded into its own frame.
    """
    if not records:
        return pd.DataFrame(), pd.DataFrame()

    sessions = pd.json_normalize(records, sep=".")
    sessions["event_count"] = sessions.get("events", pd.Series([[]] * len(sessions))).apply(
        lambda value: len(value) if isinstance(value, list) else 0
    )
    sessions = sessions.drop(columns=["events"], errors="ignore")

    events = pd.json_normalize(
        records,
        record_path="events",
        meta=["session_id", ["customer", "customer_id"], ["device", "type"]],
        sep=".",
        errors="ignore",
    )
    LOGGER.info("flattened sessions -> %d rows, %d event rows", len(sessions), len(events))
    return sessions, events


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def get_engine(db_path: str | Path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path.as_posix()}")


def read_sql(query: str, db_path: str | Path, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Execute a SQL query and return a DataFrame."""
    engine = get_engine(db_path)
    with engine.connect() as connection:
        frame = pd.read_sql(text(query), connection, params=params or {})
    LOGGER.info("SQL query returned %d rows x %d cols", *frame.shape)
    return frame
