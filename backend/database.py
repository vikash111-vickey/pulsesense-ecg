"""SQLite persistence for PulseSense sessions, symptom diaries, and deletion."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "pulsesense.db"


def get_db_path() -> Path:
    env_path = os.environ.get("PULSESENSE_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create sessions table if it does not already exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                source_label TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0,
                status_label TEXT NOT NULL,
                bpm REAL,
                abnormal_pct REAL,
                beat_count INTEGER,
                urgent_warning INTEGER NOT NULL DEFAULT 0,
                symptoms_json TEXT,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_session(
    *,
    mode: str,
    source_label: str,
    is_demo: bool,
    status_label: str,
    bpm: float | None,
    abnormal_pct: float | None,
    beat_count: int | None,
    urgent_warning: bool,
    symptoms: dict | None,
    payload: dict,
) -> str:
    """Insert a new session record and return its generated UUID."""
    init_db()
    session_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                id, created_at, mode, source_label, is_demo, status_label,
                bpm, abnormal_pct, beat_count, urgent_warning, symptoms_json, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                created_at,
                mode,
                source_label,
                1 if is_demo else 0,
                status_label,
                bpm,
                abnormal_pct,
                beat_count,
                1 if urgent_warning else 0,
                json.dumps(symptoms) if symptoms else None,
                json.dumps(payload),
            ),
        )
        conn.commit()
    return session_id


def list_sessions(limit: int = 100) -> list[dict]:
    """Return recent session summaries ordered newest-first."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, mode, source_label, is_demo, status_label,
                   bpm, abnormal_pct, beat_count, urgent_warning, symptoms_json
            FROM sessions
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    items: list[dict] = []
    for r in rows:
        items.append(
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "mode": r["mode"],
                "source_label": r["source_label"],
                "is_demo": bool(r["is_demo"]),
                "status_label": r["status_label"],
                "bpm": r["bpm"],
                "abnormal_pct": r["abnormal_pct"],
                "beat_count": r["beat_count"],
                "urgent_warning": bool(r["urgent_warning"]),
                "symptoms": json.loads(r["symptoms_json"]) if r["symptoms_json"] else None,
            }
        )
    return items


def get_session(session_id: str) -> dict | None:
    """Fetch full stored session record by ID."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "mode": row["mode"],
        "source_label": row["source_label"],
        "is_demo": bool(row["is_demo"]),
        "status_label": row["status_label"],
        "bpm": row["bpm"],
        "abnormal_pct": row["abnormal_pct"],
        "beat_count": row["beat_count"],
        "urgent_warning": bool(row["urgent_warning"]),
        "symptoms": json.loads(row["symptoms_json"]) if row["symptoms_json"] else None,
        "payload": json.loads(row["payload_json"]),
    }


def update_session_symptoms(
    session_id: str,
    *,
    symptoms: dict | None,
    urgent_warning: bool,
    symptom_urgency: dict | None = None,
) -> bool:
    """Update symptom diary and urgency warning fields for an existing session."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT payload_json FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return False
        payload = json.loads(row["payload_json"])
        if symptom_urgency is not None:
            payload["symptom_urgency"] = symptom_urgency
        cur = conn.execute(
            """
            UPDATE sessions
            SET urgent_warning = ?, symptoms_json = ?, payload_json = ?
            WHERE id = ?
            """,
            (
                1 if urgent_warning else 0,
                json.dumps(symptoms) if symptoms else None,
                json.dumps(payload),
                session_id,
            ),
        )
        conn.commit()
        return cur.rowcount > 0


def delete_session(session_id: str) -> bool:
    """Delete a single session record."""
    init_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        return cur.rowcount > 0


def delete_all_sessions() -> int:
    """Delete all stored sessions and return number of removed rows."""
    init_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM sessions")
        conn.commit()
        return int(cur.rowcount)
