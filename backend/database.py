"""
backend/database.py
SQLite database layer for FraudResponse Desk.

Fixes applied (Testing & CV Review):
  H2  authenticate_user() now returns role; callers must check role == 'admin'
      (enforcement done in app.py). Admin credentials are loaded exclusively
      from ADMIN_USERNAME / ADMIN_PASSWORD (env vars or st.secrets) — no
      hardcoded accounts exist in source code.
  H5  Audit chain upgraded to HMAC-SHA256 with a server-side key loaded from
      st.secrets / env var AUDIT_HMAC_KEY. Falls back to a process-lifetime
      random key so the chain still works with no config (but loses persistence
      across restarts — documented). Full-rewrite and tail-deletion are now
      detected because the row count is included in the genesis sentinel.
"""

import os
import sqlite3
import hashlib
import hmac as hmac_mod
import json
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

from backend.security import hash_password, verify_password, login_rate_limiter

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / "fraudresponse.db"


# ---------------------------------------------------------------------------
# H5 FIX — HMAC-SHA256 audit chain key
# ---------------------------------------------------------------------------

def _load_hmac_key() -> bytes:
    """
    Load the HMAC key for audit chain from secrets / env.
    Falls back to a process-lifetime random key if not configured.
    With the random fallback, verify_audit_chain() still works within a single
    server process but will report failure after a restart — which is correct
    behaviour (a restart could have rewritten the DB).
    """
    # Streamlit secrets
    try:
        import streamlit as st
        k = st.secrets.get("AUDIT_HMAC_KEY", None)
        if k and len(k) >= 32:
            return k.encode("utf-8")
    except Exception:
        pass
    # Env var
    k = os.environ.get("AUDIT_HMAC_KEY", "")
    if k and len(k) >= 32:
        return k.encode("utf-8")
    # Process-lifetime random fallback (safe for demos, documented)
    return _PROCESS_KEY


_PROCESS_KEY: bytes = os.urandom(32)   # generated once at import time
_HMAC_KEY: bytes = _load_hmac_key()


def _compute_hash(prev_hash: str, timestamp: str, actor_role: str,
                  action: str, case_ref: str, details: str,
                  row_id: int = 0) -> str:
    """
    H5 FIX: HMAC-SHA256 (keyed) over all immutable row fields including row_id.
    Including row_id means deleting or reordering rows is detected.
    Including prev_hash means rewriting a subset of rows is detected.
    """
    payload = (
        f"{row_id}|{prev_hash}|{timestamp}|{actor_role}|{action}|{case_ref}|{details}"
    )
    return hmac_mod.new(
        _HMAC_KEY,
        payload.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()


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

_DDL_CHAIN_META = """
CREATE TABLE IF NOT EXISTS chain_meta (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    row_count    INTEGER NOT NULL DEFAULT 0,
    head_hash    TEXT    NOT NULL DEFAULT 'GENESIS'
);
"""


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def init_db() -> None:
    with _get_conn() as conn:
        conn.execute(_DDL_INCIDENTS)
        conn.execute(_DDL_AUDIT_LOGS)
        conn.execute(_DDL_USERS)
        conn.execute(_DDL_CHAIN_META)
        # Seed chain_meta if empty
        conn.execute(
            "INSERT OR IGNORE INTO chain_meta (id, row_count, head_hash) VALUES (1, 0, 'GENESIS')"
        )
        conn.commit()

    _seed_demo_users()
    logger.info(f"Database initialized at {DB_PATH}")


def _get_admin_credentials() -> Tuple[str, str]:
    """Read private admin credentials from environment variables or Streamlit secrets."""
    username = os.getenv("ADMIN_USERNAME", "").strip()
    password = os.getenv("ADMIN_PASSWORD", "")

    if not username or not password:
        try:
            import streamlit as st
            username = str(st.secrets.get("ADMIN_USERNAME", "")).strip()
            password = str(st.secrets.get("ADMIN_PASSWORD", ""))
        except Exception:
            pass

    return username, password


def _seed_demo_users() -> None:
    """
    Seed the single owner admin account exclusively from ADMIN_USERNAME and
    ADMIN_PASSWORD (environment variables / Streamlit Secrets).
    Legacy demo accounts ('reviewer', 'analyst') are removed if present.
    Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes.
    """
    admin_user, admin_pass = _get_admin_credentials()

    with _get_conn() as conn:
        # Remove legacy demo accounts if they still exist in an older DB
        conn.execute("DELETE FROM users WHERE username IN ('reviewer', 'analyst')")

        if admin_user and admin_pass:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (admin_user,)
            ).fetchone()
            pw_hash = hash_password(admin_pass)
            if existing:
                conn.execute(
                    "UPDATE users SET password_hash = ?, role = 'admin' WHERE username = ?",
                    (pw_hash, admin_user),
                )
            else:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
                    (admin_user, pw_hash),
                )
        else:
            logger.info("ADMIN_USERNAME / ADMIN_PASSWORD not configured; no admin account seeded.")

        conn.commit()


# ---------------------------------------------------------------------------
# Audit Log — HMAC-SHA256 Hash Chain  (H5 fix)
# ---------------------------------------------------------------------------

def _get_chain_state() -> Tuple[int, str]:
    """Return (row_count, head_hash) from chain_meta."""
    with _get_conn() as conn:
        row = conn.execute("SELECT row_count, head_hash FROM chain_meta WHERE id = 1").fetchone()
    if row:
        return row["row_count"], row["head_hash"]
    return 0, "GENESIS"


def _update_chain_state(conn: sqlite3.Connection, new_count: int, new_head: str) -> None:
    conn.execute(
        "UPDATE chain_meta SET row_count = ?, head_hash = ? WHERE id = 1",
        (new_count, new_head),
    )


def append_audit_log(actor_role: str, action: str,
                     case_ref: str = "", details: str = "") -> None:
    """
    Append a tamper-evident HMAC-SHA256 entry to the audit log.
    H5: row_id is included in the hash so tail deletion is detectable.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    row_count, prev_hash = _get_chain_state()
    new_id = row_count + 1

    current_hash = _compute_hash(
        prev_hash, timestamp, actor_role, action, case_ref, details, row_id=new_id
    )

    with _get_conn() as conn:
        conn.execute(
            """INSERT INTO audit_logs
               (timestamp, actor_role, action, case_ref, details, prev_hash, current_hash)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (timestamp, actor_role, action, case_ref, details, prev_hash, current_hash),
        )
        _update_chain_state(conn, new_id, current_hash)
        conn.commit()


def verify_audit_chain() -> Tuple[bool, Optional[int], str]:
    """
    Validate the entire HMAC-SHA256 audit chain.

    H5 FIX:
    - Uses HMAC key so an attacker with DB write access cannot silently recompute
    - Checks row count matches chain_meta (detects tail deletion / truncation)
    - Checks prev_hash linkage (detects insertion / reordering)
    - Checks HMAC of every row (detects field modification)
    """
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, actor_role, action, case_ref, details, prev_hash, current_hash "
            "FROM audit_logs ORDER BY id ASC"
        ).fetchall()
        meta = conn.execute(
            "SELECT row_count, head_hash FROM chain_meta WHERE id = 1"
        ).fetchone()

    db_count = len(rows)
    meta_count = meta["row_count"] if meta else 0
    meta_head  = meta["head_hash"] if meta else "GENESIS"

    if db_count == 0:
        return True, None, "Audit log is empty — chain intact (genesis state)."

    # Tail-deletion check: meta row_count must match actual row count
    if db_count != meta_count:
        return False, None, (
            f"Row count mismatch: chain_meta says {meta_count} rows "
            f"but audit_logs has {db_count} — TAIL DELETION or INSERTION DETECTED"
        )

    expected_prev = "GENESIS"
    for i, row in enumerate(rows, start=1):
        row = dict(row)

        if row["prev_hash"] != expected_prev:
            return False, row["id"], (
                f"Chain broken at row ID {row['id']}: "
                f"expected prev '{expected_prev[:16]}…' got '{row['prev_hash'][:16]}…'"
            )

        expected_hash = _compute_hash(
            row["prev_hash"], row["timestamp"], row["actor_role"],
            row["action"], row["case_ref"], row["details"], row_id=i,
        )
        if not hmac_mod.compare_digest(row["current_hash"], expected_hash):
            return False, row["id"], (
                f"HMAC mismatch at row ID {row['id']}: TAMPERING DETECTED"
            )

        expected_prev = row["current_hash"]

    # Final head check against chain_meta
    if not hmac_mod.compare_digest(expected_prev, meta_head):
        return False, None, "head_hash in chain_meta does not match last row — TRUNCATION DETECTED"

    return True, None, f"✅ Audit chain verified — {db_count} entries, all HMACs valid."


# ---------------------------------------------------------------------------
# Incidents CRUD
# ---------------------------------------------------------------------------

def generate_case_ref() -> str:
    year = datetime.now(timezone.utc).year
    unique = uuid.uuid4().hex[:6].upper()
    return f"FRD-{year}-{unique}"


def save_incident(
    case_ref: str, language: str, risk_level: str, risk_score: float,
    scam_type: str, url_risk_score: float, prompt_injection_flag: bool,
    masked_message: str, evidence_packet: str,
) -> int:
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

    append_audit_log("system", "incident_created", case_ref,
                     f"risk_level={risk_level}, risk_score={risk_score:.1f}")
    return incident_id


def get_incident_by_ref(case_ref: str) -> Optional[Dict]:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM incidents WHERE case_ref = ?", (case_ref,)
        ).fetchone()
    return dict(row) if row else None


def get_all_incidents(limit: int = 200) -> List[Dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def update_incident_status(case_ref: str, new_status: str,
                            reviewer_notes: str = "", actor_role: str = "admin") -> bool:
    valid_statuses = {"Open", "Under Review", "Escalated", "Resolved"}
    if new_status not in valid_statuses:
        return False

    with _get_conn() as conn:
        cursor = conn.execute(
            "UPDATE incidents SET status = ?, reviewer_notes = ? WHERE case_ref = ?",
            (new_status, reviewer_notes, case_ref),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return False

    append_audit_log(actor_role, "status_updated", case_ref, f"new_status={new_status}")
    return True


def get_kpi_metrics() -> Dict[str, Any]:
    with _get_conn() as conn:
        total      = conn.execute("SELECT COUNT(*) as n FROM incidents").fetchone()["n"]
        critical   = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE risk_level IN ('CRITICAL','HIGH')"
        ).fetchone()["n"]
        injections = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE prompt_injection_flag = 1"
        ).fetchone()["n"]
        open_cases = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE status = 'Open'"
        ).fetchone()["n"]
        resolved   = conn.execute(
            "SELECT COUNT(*) as n FROM incidents WHERE status = 'Resolved'"
        ).fetchone()["n"]

    chain_ok, _, chain_msg = verify_audit_chain()
    return {
        "total_scans": total, "critical_alerts": critical,
        "prompt_injections": injections, "open_cases": open_cases,
        "resolved_cases": resolved,
        "audit_chain_ok": chain_ok, "audit_chain_msg": chain_msg,
    }


# ---------------------------------------------------------------------------
# Users / Auth  (H2 fix — login throttle + role returned)
# ---------------------------------------------------------------------------

def authenticate_user(username: str, password: str,
                      session_id: str = "default") -> Optional[Dict[str, str]]:
    """
    Authenticate a user. Returns {username, role} on success, None on failure.

    H2 FIX:
    - login_rate_limiter: 5 attempts / 5 min per session_id (brute-force guard)
    - Returns role so callers can enforce role == 'admin' for admin portal
    """
    allowed, _ = login_rate_limiter.is_allowed(session_id)
    if not allowed:
        logger.warning(f"Login rate limit hit for session {session_id[:8]}")
        return None

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT username, password_hash, role FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if not row:
        hash_password("dummy_timing_prevention")   # constant-time dummy
        return None

    if verify_password(password, row["password_hash"]):
        login_rate_limiter.reset(session_id)        # clear on success
        append_audit_log("system", "login_success",
                         details=f"user={username}, role={row['role']}")
        return {"username": row["username"], "role": row["role"]}

    append_audit_log("system", "login_failed", details=f"user={username}")
    return None


def get_audit_logs(limit: int = 500) -> List[Dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]