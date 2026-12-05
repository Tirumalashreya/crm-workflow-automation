"""SQLite persistence layer for CRM leads, approved updates, AI cache, and activity logs."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ai_assistant import AIAnalysisResult


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "crm.db"
DEFAULT_CSV_PATH = BASE_DIR / "data" / "leads.csv"

REQUIRED_CSV_COLUMNS = (
    "lead_id",
    "name",
    "company",
    "status",
    "notes",
    "email",
    "phone",
    "last_contact",
    "next_followup",
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (seconds precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection with row dictionary access."""
    resolved_path = Path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _create_tables(conn: sqlite3.Connection) -> None:
    """Ensure all CRM SQLite tables exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS leads (
            lead_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            company TEXT NOT NULL,
            status TEXT NOT NULL,
            notes TEXT NOT NULL,
            email TEXT DEFAULT '',
            phone TEXT DEFAULT '',
            last_contact TEXT DEFAULT '',
            next_followup TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            lead_id TEXT DEFAULT '',
            summary TEXT NOT NULL,
            details TEXT DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_analyses (
            lead_id TEXT PRIMARY KEY,
            note_hash TEXT NOT NULL,
            summary TEXT NOT NULL,
            buying_intent TEXT NOT NULL,
            suggested_next_action TEXT NOT NULL,
            reason TEXT NOT NULL,
            model_name TEXT NOT NULL,
            analyzed_at TEXT NOT NULL
        )
        """
    )


def _read_csv_records(csv_path: Path | str) -> list[dict[str, str]]:
    """Read lead records from a CSV file using Pandas."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Sample CSV file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_cols = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_cols)}")

    records: list[dict[str, str]] = []
    for _, row in df.iterrows():
        records.append({col: str(row[col]).strip() for col in REQUIRED_CSV_COLUMNS})
    return records


def init_db(
    db_path: Path | str = DEFAULT_DB_PATH,
    csv_path: Path | str = DEFAULT_CSV_PATH,
) -> None:
    """Create database tables and seed from CSV if the leads table is empty."""
    with get_connection(db_path) as conn:
        _create_tables(conn)
        count = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        if count == 0 and Path(csv_path).exists():
            now = _utc_now_iso()
            for record in _read_csv_records(csv_path):
                conn.execute(
                    """
                    INSERT INTO leads (
                        lead_id, name, company, status, notes,
                        email, phone, last_contact, next_followup, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["lead_id"],
                        record["name"],
                        record["company"],
                        record["status"],
                        record["notes"],
                        record["email"],
                        record["phone"],
                        record["last_contact"],
                        record["next_followup"],
                        now,
                    ),
                )


def sync_new_leads_from_csv(
    db_path: Path | str = DEFAULT_DB_PATH,
    csv_path: Path | str = DEFAULT_CSV_PATH,
) -> list[str]:
    """Insert any new leads from CSV without overwriting existing SQLite records."""
    init_db(db_path=db_path, csv_path=csv_path)
    if not Path(csv_path).exists():
        return []

    inserted_ids: list[str] = []
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        existing_ids = {
            row["lead_id"] for row in conn.execute("SELECT lead_id FROM leads").fetchall()
        }
        for record in _read_csv_records(csv_path):
            if record["lead_id"] not in existing_ids:
                conn.execute(
                    """
                    INSERT INTO leads (
                        lead_id, name, company, status, notes,
                        email, phone, last_contact, next_followup, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["lead_id"],
                        record["name"],
                        record["company"],
                        record["status"],
                        record["notes"],
                        record["email"],
                        record["phone"],
                        record["last_contact"],
                        record["next_followup"],
                        now,
                    ),
                )
                inserted_ids.append(record["lead_id"])
    return inserted_ids


def add_lead_record(
    name: str,
    company: str,
    status: str,
    notes: str,
    email: str = "",
    phone: str = "",
    last_contact: str = "",
    next_followup: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Insert a new lead into SQLite and return its generated lead_id."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT lead_id FROM leads").fetchall()
        max_num = 100
        for row in rows:
            lid = str(row["lead_id"])
            if lid.startswith("L-") and lid[2:].isdigit():
                max_num = max(max_num, int(lid[2:]))
        new_id = f"L-{max_num + 1}"
        conn.execute(
            """
            INSERT INTO leads (
                lead_id, name, company, status, notes,
                email, phone, last_contact, next_followup, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id,
                name.strip(),
                company.strip(),
                status.strip(),
                notes.strip(),
                email.strip(),
                phone.strip(),
                last_contact.strip(),
                next_followup.strip(),
                _utc_now_iso(),
            ),
        )
    return new_id


def reset_leads_from_csv(
    db_path: Path | str = DEFAULT_DB_PATH,
    csv_path: Path | str = DEFAULT_CSV_PATH,
) -> int:
    """Reset the leads table and AI cache back to the initial CSV dataset."""
    records = _read_csv_records(csv_path)
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        _create_tables(conn)
        conn.execute("DELETE FROM leads")
        conn.execute("DELETE FROM ai_analyses")
        for record in records:
            conn.execute(
                """
                INSERT INTO leads (
                    lead_id, name, company, status, notes,
                    email, phone, last_contact, next_followup, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["lead_id"],
                    record["name"],
                    record["company"],
                    record["status"],
                    record["notes"],
                    record["email"],
                    record["phone"],
                    record["last_contact"],
                    record["next_followup"],
                    now,
                ),
            )
    return len(records)


def load_leads(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Load all lead records from SQLite ordered by lead_id."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT lead_id, name, company, status, notes,
                   email, phone, last_contact, next_followup, updated_at
            FROM leads
            ORDER BY lead_id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_lead(lead_id: str, db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch a single lead record by lead_id."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT lead_id, name, company, status, notes,
                   email, phone, last_contact, next_followup, updated_at
            FROM leads
            WHERE lead_id = ?
            """,
            (lead_id,),
        ).fetchone()
    return dict(row) if row else None


def update_lead_followup(
    lead_id: str,
    new_followup_iso: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> tuple[str, str]:
    """Update next_followup for a single lead and return (previous_date, new_date)."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT next_followup FROM leads WHERE lead_id = ?",
            (lead_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Lead {lead_id!r} not found.")

        previous_date = str(row["next_followup"] or "").strip()
        conn.execute(
            "UPDATE leads SET next_followup = ?, updated_at = ? WHERE lead_id = ?",
            (new_followup_iso, _utc_now_iso(), lead_id),
        )
    return previous_date, new_followup_iso


def get_cached_ai_analysis(
    lead_id: str,
    note_hash: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> AIAnalysisResult | None:
    """Return a cached AI analysis if the lead's input hash matches."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT note_hash, summary, buying_intent, suggested_next_action, reason, model_name
            FROM ai_analyses
            WHERE lead_id = ? AND note_hash = ?
            """,
            (lead_id, note_hash),
        ).fetchone()
    if row is None:
        return None
    return AIAnalysisResult(
        success=True,
        summary=row["summary"],
        buying_intent=row["buying_intent"],
        suggested_next_action=row["suggested_next_action"],
        reason=row["reason"],
        model_name=row["model_name"],
        note_hash=row["note_hash"],
        from_cache=True,
    )


def load_all_cached_ai_analyses(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, AIAnalysisResult]:
    """Load all persisted AI analyses keyed by lead_id."""
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT lead_id, note_hash, summary, buying_intent,
                   suggested_next_action, reason, model_name
            FROM ai_analyses
            """
        ).fetchall()
    return {
        row["lead_id"]: AIAnalysisResult(
            success=True,
            summary=row["summary"],
            buying_intent=row["buying_intent"],
            suggested_next_action=row["suggested_next_action"],
            reason=row["reason"],
            model_name=row["model_name"],
            note_hash=row["note_hash"],
            from_cache=True,
        )
        for row in rows
    }


def save_ai_analysis(
    lead_id: str,
    result: AIAnalysisResult,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist a successful AI analysis in SQLite for reuse."""
    if not result.success:
        return
    init_db(db_path=db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ai_analyses (
                lead_id, note_hash, summary, buying_intent,
                suggested_next_action, reason, model_name, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lead_id) DO UPDATE SET
                note_hash = excluded.note_hash,
                summary = excluded.summary,
                buying_intent = excluded.buying_intent,
                suggested_next_action = excluded.suggested_next_action,
                reason = excluded.reason,
                model_name = excluded.model_name,
                analyzed_at = excluded.analyzed_at
            """,
            (
                lead_id,
                result.note_hash,
                result.summary,
                result.buying_intent,
                result.suggested_next_action,
                result.reason,
                result.model_name,
                _utc_now_iso(),
            ),
        )
