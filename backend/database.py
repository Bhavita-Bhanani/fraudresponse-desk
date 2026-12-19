"""
backend/database.py
SQLite database layer for FraudResponse Desk.

Tables:
  - incidents   : fraud scan records with evidence packets
  - audit_logs  : tamper-evident SHA-256 hash-chained audit trail
  - users       : RBAC user accounts (hashed passwords, never raw)

Security:
  - All queries use parameterized statements (no string interpolation)
  - Passwords stored as PBKDF2-HMAC-SHA256 (never plaintext)
  - Audit log is hash-chained: each row includes prev_hash + current_hash
  - verify_audit_chain() detects any tampering
"""

import sqlite3
import hashlib
import json
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

from backend.security import hash_password, verify_password

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / "fraudresponse.db"

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_DDL_INCIDENTS = """
CREATE TABLE IF NOT EXISTS incidents (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    case_ref         TEXT    NOT NULL UNIQUE,
    timestamp        TEXT    NOT NULL,
    language         TEXT    DEFAULT 'en',
    risk_level       TEXT    NOT NULL,
    risk_score       REAL    NOT NULL,
    scam_type        TEXT    DEFAULT 'unknown',
    url_risk_score   REAL    DEFAULT 0.0,
    prompt_injection_flag INTEGER DEFAULT 0,
    masked_message   TEXT    NOT NULL,
    evidence_packet  TEXT,
    status           TEXT    DEFAULT 'Open',
    reviewer_notes   TEXT    DEFAULT ''
);
"""

_DDL_AUDIT_LOGS = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT    NOT NULL,
    actor_role    TEXT    NOT NULL,
    action        TEXT    NOT NULL,
    case_ref      TEXT    DEFAULT '',
    details       TEXT    DEFAULT '',
    prev_hash     TEXT    NOT NULL,
    current_hash  TEXT    NOT NULL
);
"""

_DDL_USERS = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'user'
);
"""


# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

def _get_conn() -> sqlite3.Connection:
    """Return a SQLite connection with row_factory for dict-like access."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def init_db() -> None:
    """
    Initialize database: create tables and seed demo users.
    Safe to call on every startup (idempotent).
    """
    with _get_conn() as conn:
        conn.execute(_DDL_INCIDENTS)
        conn.execute(_DDL_AUDIT_LOGS)
        conn.execute(_DDL_USERS)
        conn.commit()

    _seed_demo_users()
    logger.info(f"Database initialized at {DB_PATH}")


def _seed_demo_users() -> None:
    """
    Seed a demo reviewer account for the Admin Portal.
    Credentials (demo-only, documented in README):
      reviewer / Admin@Fraud2026
    Password is stored as PBKDF2-HMAC-SHA256 — never plaintext.
    """
    demo_accounts = [
        ("reviewer", "Admin@Fraud2026", "admin"),
        ("analyst",  "Analyst@2026",   "user"),
    ]
    with _get_conn() as conn:
        for username, password, role in demo_accounts:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if not existing:
                pw_hash = hash_password(password)
                conn.execute(
                    "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                    (username, pw_hash, role),
                )
        conn.commit()


# ---------------------------------------------------------------------------
# Audit Log — SHA-256 Hash Chain
# ---------------------------------------------------------------------------

def _compute_hash(prev_hash: str, timestamp: str, actor_role: str,
                  action: str, case_ref: str, details: str) -> str:
    """Compute SHA-256 hash for one audit log row."""
    payload = f"{prev_hash}|{timestamp}|{actor_role}|{action}|{case_ref}|{details}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _get_last_audit_hash() -> str:
    """Return the current_hash of the most recent audit log entry, or genesis."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT current_hash FROM audit_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return row["current_hash"] if row else "GENESIS"


def append_audit_log(actor_role: str, action: str,
                     case_ref: str = "", details: str = "") -> None:
    """
    Append a tamper-evident entry to the audit log.
    Each row hashes (prev_hash | timestamp | actor_role | action | case_ref | details).
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    prev_hash = _get_last_audit_hash()
    current_hash = _compute_hash(prev_hash, timestamp, actor_role, action, case_ref, details)

    with _get_conn() as conn:
        conn.execute(
            """INSERT INTO audit_logs
               (timestamp, actor_role, action, case_ref, details, prev_hash, current_hash)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (timestamp, actor_role, action, case_ref, details, prev_hash, current_hash),
        )
        conn.commit()


def verify_audit_chain() -> Tuple[bool, Optional[int], str]:
    """
    Validate the entire SHA-256 audit chain from genesis to latest record.

    Returns:
        (is_valid: bool, failing_row_id: int | None, message: str)
    """
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, actor_role, action, case_ref, details, prev_hash, current_hash "
            "FROM audit_logs ORDER BY id ASC"
        ).fetchall()

    if not rows:
        return True, None, "Audit log is empty — chain intact (genesis state)."

    expected_prev = "GENESIS"
    for row in rows:
        row = dict(row)
        # Verify prev_hash linkage
        if row["prev_hash"] != expected_prev:
            msg = (f"Chain broken at row ID {row['id']}: "
                   f"expected prev_hash '{expected_prev[:16]}…' "
                   f"but found '{row['prev_hash'][:16]}…'")
            return False, row["id"], msg

        # Recompute expected hash
        expected_hash = _compute_hash(
            row["prev_hash"], row["timestamp"], row["actor_role"],
            row["action"], row["case_ref"], row["details"],
        )
        if row["current_hash"] != expected_hash:
            msg = (f"Hash mismatch at row ID {row['id']}: "
                   f"stored='{row['current_hash'][:16]}…' "
                   f"computed='{expected_hash[:16]}…' — TAMPERING DETECTED")
            return False, row["id"], msg

        expected_prev = row["current_hash"]

    return True, None, f"✅ Audit chain verified — {len(rows)} entries, all hashes valid."


# ---------------------------------------------------------------------------
# Incidents CRUD
# ---------------------------------------------------------------------------

def generate_case_ref() -> str:
    """Generate a unique case reference ID: FRD-YYYY-XXXX."""
    year = datetime.now(timezone.utc).year
    unique = uuid.uuid4().hex[:6].upper()
    return f"FRD-{year}-{unique}"


def save_incident(
    case_ref: str,
    language: str,
    risk_level: str,
    risk_score: float,
    scam_type: str,
    url_risk_score: float,
    prompt_injection_flag: bool,
    masked_message: str,
    evidence_packet: str,
) -> int:
    """
    Insert a new incident record. Returns the new row id.
    masked_message must be pre-redacted by mask_pii() before calling this.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cursor = conn.execute(
            """INSERT INTO incidents
               (case_ref, timestamp, language, risk_level, risk_score, scam_type,
                url_risk_score, prompt_injection_flag, masked_message, evidence_packet, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Open')""",
            (case_ref, timestamp, language, risk_level, float(risk_score),
             scam_type, float(url_risk_score), int(prompt_injection_flag),
             masked_message, evidence_packet),
        )
        conn.commit()
        incident_id = cursor.lastrowid

    append_audit_log(
        actor_role="system",
        action="incident_created",
        case_ref=case_ref,
        details=f"risk_level={risk_level}, risk_score={risk_score:.1f}",
    )
    return incident_id


def get_incident_by_ref(case_ref: str) -> Optional[Dict]:
    """Fetch a single incident by case reference ID."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM incidents WHERE case_ref = ?", (case_ref,)
        ).fetchone()
    return dict(row) if row else None


def get_all_incidents(limit: int = 200) -> List[Dict]:
    """Fetch recent incidents for admin view, ordered newest first."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def update_incident_status(case_ref: str, new_status: str,
                            reviewer_notes: str = "", actor_role: str = "admin") -> bool:
    """
    Update incident status and reviewer notes.
    Valid statuses: Open, Under Review, Escalated, Resolved
    """
    valid_statuses = {"Open", "Under Review", "Escalated", "Resolved"}
    if new_status not in valid_statuses:
        logger.error(f"Invalid status: {new_status}")
        return False

    with _get_conn() as conn:
        cursor = conn.execute(
            "UPDATE incidents SET status = ?, reviewer_notes = ? WHERE case_ref = ?",
            (new_status, reviewer_notes, case_ref),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return False

    append_audit_log(
        actor_role=actor_role,
        action="status_updated",
        case_ref=case_ref,
        details=f"new_status={new_status}",
    )
    return True


def get_kpi_metrics() -> Dict[str, Any]:
    """Return dashboard KPI counts for the admin portal."""
    with _get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) as n FROM incidents").fetchone()["n"]
        critical = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE risk_level IN ('CRITICAL', 'HIGH')"
        ).fetchone()["n"]
        injections = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE prompt_injection_flag = 1"
        ).fetchone()["n"]
        open_cases = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE status = 'Open'"
        ).fetchone()["n"]
        resolved = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE status = 'Resolved'"
        ).fetchone()["n"]

    chain_ok, _, chain_msg = verify_audit_chain()

    return {
        "total_scans": total,
        "critical_alerts": critical,
        "prompt_injections": injections,
        "open_cases": open_cases,
        "resolved_cases": resolved,
        "audit_chain_ok": chain_ok,
        "audit_chain_msg": chain_msg,
    }


# ---------------------------------------------------------------------------
# Users / Auth
# ---------------------------------------------------------------------------

def authenticate_user(username: str, password: str) -> Optional[Dict[str, str]]:
    """
    Authenticate a user. Returns user dict {username, role} on success, None on failure.
    Uses constant-time comparison to prevent timing attacks.
    """
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT username, password_hash, role FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if not row:
        # Perform dummy hash to prevent timing oracle
        hash_password("dummy_timing_prevention")
        return None

    if verify_password(password, row["password_hash"]):
        return {"username": row["username"], "role": row["role"]}
    return None


def get_audit_logs(limit: int = 500) -> List[Dict]:
    """Return recent audit log entries for the admin viewer."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
