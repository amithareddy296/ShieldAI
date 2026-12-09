"""
SQLite Database Layer for ShieldAI - Multimodal Spam Detection.

Manages the `users` and `scan_history` tables using parameterized SQL queries
and strict per-user access filtering.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import sqlite3
from typing import Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "shieldai.db")


def _resolve_db_path(db_path: str | None = None) -> str:
    """Resolve the active SQLite database file path."""
    return db_path or os.environ.get("SHIELDAI_DB_PATH") or DEFAULT_DB_PATH


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign-key enforcement."""
    resolved = _resolve_db_path(db_path)
    parent_dir = os.path.dirname(resolved)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create the `users` and `scan_history` tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                modality TEXT NOT NULL,
                submitted_text TEXT,
                image_filename TEXT,
                prediction TEXT NOT NULL,
                spam_probability REAL,
                ham_probability REAL,
                confidence_score REAL,
                signals_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_scan_history_user_id ON scan_history (user_id, id DESC);"
        )
        conn.commit()


def _utc_timestamp() -> str:
    """Return a clean UTC timestamp string for database storage."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# User Operations
# ---------------------------------------------------------------------------

def create_user(
    username: str,
    email: str,
    password_hash: str,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Insert a new user record and return the created user dictionary."""
    normalized_email = email.strip().lower()
    created_at = _utc_timestamp()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO users (username, email, password_hash, created_at)
            VALUES (?, ?, ?, ?);
            """,
            (username.strip(), normalized_email, password_hash, created_at),
        )
        conn.commit()
        user_id = cursor.lastrowid
        row = conn.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
    if row is None:
        raise RuntimeError("Failed to retrieve newly created user record.")
    return dict(row)


def get_user_by_email(email: str, db_path: str | None = None) -> dict[str, Any] | None:
    """Fetch a user record (including password_hash for verification) by email."""
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, created_at FROM users WHERE email = ?;",
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: str | None = None) -> dict[str, Any] | None:
    """Fetch public user profile fields by user ID (excludes password_hash)."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def get_user_with_hash_by_id(user_id: int, db_path: str | None = None) -> dict[str, Any] | None:
    """Fetch user record including password_hash for password change verification."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, created_at FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def update_user_profile(
    user_id: int,
    username: str,
    email: str,
    db_path: str | None = None,
) -> dict[str, Any] | None:
    """Update username and email for an existing user."""
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE users
            SET username = ?, email = ?
            WHERE id = ?;
            """,
            (username.strip(), normalized_email, user_id),
        )
        conn.commit()
    return get_user_by_id(user_id, db_path=db_path)


def update_user_password(
    user_id: int,
    password_hash: str,
    db_path: str | None = None,
) -> None:
    """Update the hashed password for a user."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?;",
            (password_hash, user_id),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Scan History & Dashboard Analytics Operations
# ---------------------------------------------------------------------------

def insert_scan_history(
    user_id: int,
    modality: str,
    submitted_text: str | None,
    image_filename: str | None,
    prediction: str,
    spam_probability: float | None,
    ham_probability: float | None,
    confidence_score: float | None,
    signals: list[str],
    db_path: str | None = None,
) -> dict[str, Any]:
    """Save a completed scan to the logged-in user's history."""
    created_at = _utc_timestamp()
    signals_json = json.dumps(signals)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_history (
                user_id, modality, submitted_text, image_filename,
                prediction, spam_probability, ham_probability,
                confidence_score, signals_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                user_id,
                modality,
                submitted_text,
                image_filename,
                prediction,
                spam_probability,
                ham_probability,
                confidence_score,
                signals_json,
                created_at,
            ),
        )
        conn.commit()
        scan_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM scan_history WHERE id = ? AND user_id = ?;",
            (scan_id, user_id),
        ).fetchone()
    if row is None:
        raise RuntimeError("Failed to retrieve newly created scan record.")
    return _serialize_scan_row(row)


def _serialize_scan_row(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite scan_history Row into a template/JSON-friendly dict."""
    data = dict(row)
    try:
        data["signals"] = json.loads(data.get("signals_json") or "[]")
    except json.JSONDecodeError:
        data["signals"] = []
    data["is_spam"] = data["prediction"] == "Spam"

    parts: list[str] = []
    if data.get("submitted_text"):
        txt = data["submitted_text"]
        parts.append(txt[:65] + ("..." if len(txt) > 65 else ""))
    if data.get("image_filename"):
        parts.append(f"[Image: {data['image_filename']}]")
    data["input_summary"] = " | ".join(parts) if parts else "—"
    return data


def get_user_scan_history(
    user_id: int,
    verdict_filter: str = "all",
    modality_filter: str = "all",
    search_query: str = "",
    limit: int | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch scan history rows strictly scoped to `user_id`."""
    clauses = ["user_id = ?"]
    params: list[Any] = [user_id]

    if verdict_filter == "spam":
        clauses.append("prediction = ?")
        params.append("Spam")
    elif verdict_filter == "safe":
        clauses.append("prediction = ?")
        params.append("Not Spam")

    if modality_filter in {"Text Only", "Image Only", "Multimodal"}:
        clauses.append("modality = ?")
        params.append(modality_filter)

    cleaned_search = search_query.strip()
    if cleaned_search:
        like_term = f"%{cleaned_search}%"
        clauses.append("(COALESCE(submitted_text, '') LIKE ? OR COALESCE(image_filename, '') LIKE ?)")
        params.extend([like_term, like_term])

    sql = f"SELECT * FROM scan_history WHERE {' AND '.join(clauses)} ORDER BY id DESC"
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(limit)
    sql += ";"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [_serialize_scan_row(row) for row in rows]


def get_scan_by_id_for_user(
    scan_id: int,
    user_id: int,
    db_path: str | None = None,
) -> dict[str, Any] | None:
    """Fetch a single scan record only if it belongs to `user_id`."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM scan_history WHERE id = ? AND user_id = ?;",
            (scan_id, user_id),
        ).fetchone()
    return _serialize_scan_row(row) if row else None


def delete_scan_for_user(
    scan_id: int,
    user_id: int,
    db_path: str | None = None,
) -> bool:
    """Delete a single scan record owned by `user_id`."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM scan_history WHERE id = ? AND user_id = ?;",
            (scan_id, user_id),
        )
        conn.commit()
    return cursor.rowcount > 0


def clear_user_scan_history(user_id: int, db_path: str | None = None) -> int:
    """Delete all scan history rows belonging to `user_id`."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM scan_history WHERE user_id = ?;",
            (user_id,),
        )
        conn.commit()
    return cursor.rowcount


def get_user_dashboard_stats(user_id: int, db_path: str | None = None) -> dict[str, Any]:
    """Compute real analytics and chart data from SQLite for `user_id`."""
    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN prediction = 'Spam' THEN 1 ELSE 0 END), 0) AS spam_detections,
                COALESCE(SUM(CASE WHEN prediction = 'Not Spam' THEN 1 ELSE 0 END), 0) AS safe_detections,
                COALESCE(SUM(CASE WHEN modality = 'Text Only' THEN 1 ELSE 0 END), 0) AS text_scans,
                COALESCE(SUM(CASE WHEN modality = 'Image Only' THEN 1 ELSE 0 END), 0) AS image_scans,
                COALESCE(SUM(CASE WHEN modality = 'Multimodal' THEN 1 ELSE 0 END), 0) AS multimodal_scans,
                COALESCE(AVG(confidence_score), 0.0) AS avg_score
            FROM scan_history
            WHERE user_id = ?;
            """,
            (user_id,),
        ).fetchone()

        recent_rows = conn.execute(
            """
            SELECT * FROM scan_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 8;
            """,
            (user_id,),
        ).fetchall()

    total = int(agg["total_scans"])
    spam_count = int(agg["spam_detections"])
    safe_count = int(agg["safe_detections"])
    spam_rate = round((spam_count / total) * 100.0, 1) if total > 0 else 0.0
    safe_rate = round((safe_count / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total_scans": total,
        "spam_detections": spam_count,
        "safe_detections": safe_count,
        "text_scans": int(agg["text_scans"]),
        "image_scans": int(agg["image_scans"]),
        "multimodal_scans": int(agg["multimodal_scans"]),
        "spam_rate": spam_rate,
        "safe_rate": safe_rate,
        "avg_score": round(float(agg["avg_score"]), 1) if total > 0 else 0.0,
        "recent_activity": [_serialize_scan_row(r) for r in recent_rows],
    }
