"""
Database Layer for ShieldAI - Multimodal Spam Detection.

Supports both local SQLite (default: shieldai.db) and PostgreSQL when a
DATABASE_URL / SHIELDAI_DB_PATH PostgreSQL connection string is configured.
All SQL queries are parameterized and strictly scoped by user_id.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import sqlite3
from typing import Any, Iterator

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "shieldai.db")


class DuplicateEmailError(ValueError):
    """Raised when attempting to store an email address already in use."""


def _resolve_db_target(db_path: str | None = None) -> str:
    """Resolve the active database path or PostgreSQL connection URL."""
    target = (
        db_path
        or os.environ.get("SHIELDAI_DB_PATH")
        or os.environ.get("DATABASE_URL")
        or DEFAULT_DB_PATH
    ).strip()
    if target.startswith("postgres://"):
        return "postgresql://" + target[len("postgres://"):]
    return target


def is_postgres(db_path: str | None = None) -> bool:
    """Return True when the configured target is a PostgreSQL connection URL."""
    return _resolve_db_target(db_path).startswith("postgresql://")


@contextmanager
def get_connection(db_path: str | None = None) -> Iterator[tuple[Any, bool]]:
    """
    Yield a (connection, is_pg) pair and close it cleanly on exit.
    Enforces SQLite foreign keys and PostgreSQL dict_row results.
    """
    target = _resolve_db_target(db_path)
    if target.startswith("postgresql://"):
        import psycopg
        from psycopg.rows import dict_row

        conn = psycopg.connect(target, row_factory=dict_row, connect_timeout=10)
        try:
            yield conn, True
        finally:
            conn.close()
    else:
        parent_dir = os.path.dirname(target)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        conn = sqlite3.connect(target)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn, False
        finally:
            conn.close()


def _exec(conn: Any, is_pg: bool, sql: str, params: tuple[Any, ...] = ()):
    """Execute a parameterized query using `%s` on PostgreSQL or `?` on SQLite."""
    query = sql.replace("?", "%s") if is_pg else sql
    return conn.execute(query, params)


def init_db(db_path: str | None = None) -> None:
    """Create the `users` and `scan_history` tables if they do not exist."""
    with get_connection(db_path) as (conn, is_pg):
        if is_pg:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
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
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                    modality TEXT NOT NULL,
                    submitted_text TEXT,
                    image_filename TEXT,
                    prediction TEXT NOT NULL,
                    spam_probability DOUBLE PRECISION,
                    ham_probability DOUBLE PRECISION,
                    confidence_score DOUBLE PRECISION,
                    signals_json TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contact_messages (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER REFERENCES users (id) ON DELETE SET NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        else:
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
                """
                CREATE TABLE IF NOT EXISTS contact_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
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

def _is_unique_violation(exc: Exception) -> bool:
    """Return True if a SQLite or PostgreSQL exception is a uniqueness violation."""
    if isinstance(exc, sqlite3.IntegrityError):
        return "unique" in str(exc).lower()
    return exc.__class__.__name__ == "UniqueViolation" or "unique" in str(exc).lower()


def create_user(
    username: str,
    email: str,
    password_hash: str,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Insert a new user record and return the created user dictionary."""
    normalized_email = email.strip().lower()
    created_at = _utc_timestamp()
    with get_connection(db_path) as (conn, is_pg):
        try:
            if is_pg:
                cur = _exec(
                    conn,
                    is_pg,
                    """
                    INSERT INTO users (username, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    RETURNING id;
                    """,
                    (username.strip(), normalized_email, password_hash, created_at),
                )
                created_row = cur.fetchone()
                user_id = created_row["id"] if created_row else None
            else:
                cur = _exec(
                    conn,
                    is_pg,
                    """
                    INSERT INTO users (username, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (username.strip(), normalized_email, password_hash, created_at),
                )
                user_id = cur.lastrowid
            conn.commit()
        except Exception as exc:
            conn.rollback()
            if _is_unique_violation(exc):
                raise DuplicateEmailError("An account with this email already exists.") from exc
            raise

        row = _exec(
            conn,
            is_pg,
            "SELECT id, username, email, created_at FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
    if row is None:
        raise RuntimeError("Failed to retrieve newly created user record.")
    return dict(row)


def get_user_by_email(email: str, db_path: str | None = None) -> dict[str, Any] | None:
    """Fetch a user record (including password_hash for verification) by email."""
    normalized_email = email.strip().lower()
    with get_connection(db_path) as (conn, is_pg):
        row = _exec(
            conn,
            is_pg,
            "SELECT id, username, email, password_hash, created_at FROM users WHERE email = ?;",
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_users_by_username(username: str, db_path: str | None = None) -> list[dict[str, Any]]:
    """Fetch user records matching username case-insensitively for login convenience."""
    cleaned = username.strip()
    with get_connection(db_path) as (conn, is_pg):
        rows = _exec(
            conn,
            is_pg,
            "SELECT id, username, email, password_hash, created_at FROM users WHERE LOWER(username) = LOWER(?);",
            (cleaned,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_user_by_id(user_id: int, db_path: str | None = None) -> dict[str, Any] | None:
    """Fetch public user profile fields by user ID (excludes password_hash)."""
    with get_connection(db_path) as (conn, is_pg):
        row = _exec(
            conn,
            is_pg,
            "SELECT id, username, email, created_at FROM users WHERE id = ?;",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def get_user_with_hash_by_id(user_id: int, db_path: str | None = None) -> dict[str, Any] | None:
    """Fetch user record including password_hash for password change verification."""
    with get_connection(db_path) as (conn, is_pg):
        row = _exec(
            conn,
            is_pg,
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
    with get_connection(db_path) as (conn, is_pg):
        try:
            _exec(
                conn,
                is_pg,
                """
                UPDATE users
                SET username = ?, email = ?
                WHERE id = ?;
                """,
                (username.strip(), normalized_email, user_id),
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            if _is_unique_violation(exc):
                raise DuplicateEmailError("Another account is already using that email address.") from exc
            raise
    return get_user_by_id(user_id, db_path=db_path)


def update_user_password(
    user_id: int,
    password_hash: str,
    db_path: str | None = None,
) -> None:
    """Update the hashed password for a user."""
    with get_connection(db_path) as (conn, is_pg):
        _exec(
            conn,
            is_pg,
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

    with get_connection(db_path) as (conn, is_pg):
        params = (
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
        )
        if is_pg:
            cur = _exec(
                conn,
                is_pg,
                """
                INSERT INTO scan_history (
                    user_id, modality, submitted_text, image_filename,
                    prediction, spam_probability, ham_probability,
                    confidence_score, signals_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id;
                """,
                params,
            )
            created_row = cur.fetchone()
            scan_id = created_row["id"] if created_row else None
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contact_messages (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER REFERENCES users (id) ON DELETE SET NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        else:
            cur = _exec(
                conn,
                is_pg,
                """
                INSERT INTO scan_history (
                    user_id, modality, submitted_text, image_filename,
                    prediction, spam_probability, ham_probability,
                    confidence_score, signals_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                params,
            )
            scan_id = cur.lastrowid
        conn.commit()

        row = _exec(
            conn,
            is_pg,
            "SELECT * FROM scan_history WHERE id = ? AND user_id = ?;",
            (scan_id, user_id),
        ).fetchone()
    if row is None:
        raise RuntimeError("Failed to retrieve newly created scan record.")
    return _serialize_scan_row(row)


def _serialize_scan_row(row: Any) -> dict[str, Any]:
    """Convert a database scan_history row into a template/JSON-friendly dict."""
    data = dict(row)
    try:
        data["signals"] = json.loads(data.get("signals_json") or "[]")
    except json.JSONDecodeError:
        data["signals"] = []
    data["is_spam"] = data["prediction"] == "Spam"
    data["is_suspicious"] = data["prediction"] == "Suspicious"
    data["classification"] = (
        "SPAM"
        if data["prediction"] == "Spam"
        else ("SUSPICIOUS" if data["prediction"] == "Suspicious" else "SAFE")
    )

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
    elif verdict_filter == "suspicious":
        clauses.append("prediction = ?")
        params.append("Suspicious")
    elif verdict_filter == "safe":
        clauses.append("prediction = ?")
        params.append("Not Spam")

    if modality_filter in {"Text Only", "Image Only", "Multimodal"}:
        clauses.append("modality = ?")
        params.append(modality_filter)

    cleaned_search = search_query.strip()
    if cleaned_search:
        like_term = f"%{cleaned_search}%"
        clauses.append("(LOWER(COALESCE(submitted_text, '')) LIKE LOWER(?) OR LOWER(COALESCE(image_filename, '')) LIKE LOWER(?))")
        params.extend([like_term, like_term])

    sql = f"SELECT * FROM scan_history WHERE {' AND '.join(clauses)} ORDER BY id DESC"
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(limit)
    sql += ";"

    with get_connection(db_path) as (conn, is_pg):
        rows = _exec(conn, is_pg, sql, tuple(params)).fetchall()
    return [_serialize_scan_row(row) for row in rows]


def get_scan_by_id_for_user(
    scan_id: int,
    user_id: int,
    db_path: str | None = None,
) -> dict[str, Any] | None:
    """Fetch a single scan record only if it belongs to `user_id`."""
    with get_connection(db_path) as (conn, is_pg):
        row = _exec(
            conn,
            is_pg,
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
    with get_connection(db_path) as (conn, is_pg):
        cur = _exec(
            conn,
            is_pg,
            "DELETE FROM scan_history WHERE id = ? AND user_id = ?;",
            (scan_id, user_id),
        )
        conn.commit()
    return cur.rowcount > 0


def clear_user_scan_history(user_id: int, db_path: str | None = None) -> int:
    """Delete all scan history rows belonging to `user_id`."""
    with get_connection(db_path) as (conn, is_pg):
        cur = _exec(
            conn,
            is_pg,
            "DELETE FROM scan_history WHERE user_id = ?;",
            (user_id,),
        )
        conn.commit()
    return cur.rowcount


def get_user_dashboard_stats(user_id: int, db_path: str | None = None) -> dict[str, Any]:
    """Compute real analytics and chart data from the active database for `user_id`."""
    with get_connection(db_path) as (conn, is_pg):
        agg = _exec(
            conn,
            is_pg,
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN prediction = 'Spam' THEN 1 ELSE 0 END), 0) AS spam_detections,
                COALESCE(SUM(CASE WHEN prediction = 'Suspicious' THEN 1 ELSE 0 END), 0) AS suspicious_detections,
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

        recent_rows = _exec(
            conn,
            is_pg,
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
    suspicious_count = int(agg["suspicious_detections"])
    safe_count = int(agg["safe_detections"])
    spam_rate = round((spam_count / total) * 100.0, 1) if total > 0 else 0.0
    safe_rate = round((safe_count / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total_scans": total,
        "spam_detections": spam_count,
        "suspicious_detections": suspicious_count,
        "safe_detections": safe_count,
        "text_scans": int(agg["text_scans"]),
        "image_scans": int(agg["image_scans"]),
        "multimodal_scans": int(agg["multimodal_scans"]),
        "spam_rate": spam_rate,
        "safe_rate": safe_rate,
        "avg_score": round(float(agg["avg_score"]), 1) if total > 0 else 0.0,
        "recent_activity": [_serialize_scan_row(r) for r in recent_rows],
    }


def insert_contact_message(
    name: str,
    email: str,
    subject: str,
    message: str,
    user_id: int | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Persist a contact form submission into the database."""
    created_at = _utc_timestamp()
    cleaned_name = name.strip()
    normalized_email = email.strip().lower()
    cleaned_subject = subject.strip()
    cleaned_message = message.strip()

    with get_connection(db_path) as (conn, is_pg):
        params = (user_id, cleaned_name, normalized_email, cleaned_subject, cleaned_message, created_at)
        if is_pg:
            cur = _exec(
                conn,
                is_pg,
                """
                INSERT INTO contact_messages (user_id, name, email, subject, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                RETURNING id;
                """,
                params,
            )
            row = cur.fetchone()
            msg_id = row["id"] if row else None
        else:
            cur = _exec(
                conn,
                is_pg,
                """
                INSERT INTO contact_messages (user_id, name, email, subject, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                params,
            )
            msg_id = cur.lastrowid
        conn.commit()

    return {
        "id": msg_id,
        "user_id": user_id,
        "name": cleaned_name,
        "email": normalized_email,
        "subject": cleaned_subject,
        "message": cleaned_message,
        "created_at": created_at,
    }


def get_public_platform_stats(db_path: str | None = None) -> dict[str, Any]:
    """Return real aggregate platform counts from the database without fabrication."""
    try:
        with get_connection(db_path) as (conn, is_pg):
            scan_agg = _exec(
                conn,
                is_pg,
                """
                SELECT
                    COUNT(*) AS total_scans,
                    COALESCE(SUM(CASE WHEN prediction = 'Spam' THEN 1 ELSE 0 END), 0) AS spam_detections,
                    COALESCE(SUM(CASE WHEN prediction = 'Not Spam' THEN 1 ELSE 0 END), 0) AS safe_detections
                FROM scan_history;
                """,
            ).fetchone()
            user_agg = _exec(
                conn,
                is_pg,
                "SELECT COUNT(*) AS total_users FROM users;",
            ).fetchone()
        return {
            "total_scans": int(scan_agg["total_scans"]) if scan_agg else 0,
            "spam_detections": int(scan_agg["spam_detections"]) if scan_agg else 0,
            "safe_detections": int(scan_agg["safe_detections"]) if scan_agg else 0,
            "total_users": int(user_agg["total_users"]) if user_agg else 0,
        }
    except Exception:
        return {
            "total_scans": 0,
            "spam_detections": 0,
            "safe_detections": 0,
            "total_users": 0,
        }
