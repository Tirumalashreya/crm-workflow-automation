"""Persistent SQLite activity logger for CRM audits, AI calls, and human approvals."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from db import DEFAULT_DB_PATH, get_connection, init_db


EVENT_CRM_CHECK_RUN = "CRM_CHECK_RUN"
EVENT_DUPLICATE_DETECTED = "DUPLICATE_DETECTED"
EVENT_OVERDUE_DETECTED = "OVERDUE_DETECTED"
EVENT_AI_ANALYSIS = "AI_ANALYSIS"
EVENT_FOLLOWUP_APPROVED = "FOLLOWUP_APPROVED"
EVENT_DATA_RESET = "DATA_RESET"


def log_activity(
    event_type: str,
    summary: str,
    details: dict[str, Any] | str | None = None,
    lead_id: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Record a persistent CRM event in the SQLite activity_logs table."""
    init_db(db_path=db_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if details is None:
        details_str = ""
    elif isinstance(details, str):
        details_str = details
    else:
        details_str = json.dumps(details, default=str)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO activity_logs (timestamp, event_type, lead_id, summary, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp, event_type, lead_id or "", summary, details_str),
        )
        return int(cursor.lastrowid)


def fetch_activity_logs(
    db_path: Path | str = DEFAULT_DB_PATH,
    event_type: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Retrieve recent activity log entries, newest first."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        if event_type and event_type != "All":
            rows = conn.execute(
                """
                SELECT id, timestamp, event_type, lead_id, summary, details
                FROM activity_logs
                WHERE event_type = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (event_type, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, timestamp, event_type, lead_id, summary, details
                FROM activity_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(row) for row in rows]
