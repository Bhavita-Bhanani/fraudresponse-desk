"""
backend/security.py
Security-by-design layer for FraudResponse Desk.

Provides:
  - sanitize_input()        : strip control bytes, XSS, SQL injection patterns
  - detect_prompt_injection(): flag LLM hijack attempts
  - mask_pii()              : redact Pakistani CNIC, mobile, IBAN, OTP, email
  - hash_password()         : PBKDF2-HMAC-SHA256 password hashing
  - verify_password()       : constant-time password verification
  - RateLimiter             : in-memory sliding-window rate limiter

SECURITY NOTE: This module never logs raw PII. All redaction happens before
any external API call or storage operation.
"""

import re
import html
import hashlib
import hmac
import os
import time
import unicodedata
from typing import Tuple, Dict, Optional


# ---------------------------------------------------------------------------
# 1. Input Sanitization
# ---------------------------------------------------------------------------

# Patterns that look like SQL control injection
_SQL_INJECTION_PATTERNS = re.compile(
    r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|EXEC|UNION|SCRIPT)\b"
    r"|\-\-|\;|\bOR\b\s+['\"0-9]|\bAND\b\s+['\"0-9])",
    re.IGNORECASE,
)

# XSS / HTML injection patterns
_XSS_PATTERNS = re.compile(
    r"<\s*(script|iframe|object|embed|form|input|img|svg|link|style|meta)"
    r"[^>]*>|javascript\s*:|vbscript\s*:|on\w+\s*=",
    re.IGNORECASE,
)

# Control characters (keep tab, newline, carriage return; remove others)
_CONTROL_CHARS = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]"
)


def sanitize_input(text: str, max_len: int = 2000) -> str:
    """
    Sanitize user-provided text input.

    Steps:
      1. Type guard — ensure string
      2. Truncate to max_len
      3. Unicode NFC normalization
      4. Strip null/control bytes
      5. Neutralize dangerous protocol handlers (javascript:, vbscript:)
      6. Escape HTML special characters (XSS prevention)
      7. Flag and neutralize SQL-like control abuse (replace with spaces)
      8. Normalize whitespace

    Returns cleaned string safe for storage and downstream processing.
    """
    if not isinstance(text, str):
        text = str(text)

    # Truncate
    text = text[:max_len]

    # Unicode normalize
    text = unicodedata.normalize("NFC", text)

    # Remove control chars (preserve \t \n \r)
    text = _CONTROL_CHARS.sub(" ", text)

    # Neutralize dangerous protocol handlers BEFORE html.escape
    # (html.escape won't remove plain-text "javascript:" occurrences)
    text = re.sub(r'javascript\s*:', 'javascript_blocked:', text, flags=re.IGNORECASE)
    text = re.sub(r'vbscript\s*:', 'vbscript_blocked:', text, flags=re.IGNORECASE)

    # Escape HTML entities to prevent XSS if rendered in browser
    text = html.escape(text, quote=True)

    # Neutralize SQL injection patterns (replace keywords with harmless equivalents)
    text = _SQL_INJECTION_PATTERNS.sub(lambda m: " " * len(m.group()), text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# 2. Prompt Injection Detection
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    # Direct override attempts
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior)\s+",
    r"forget\s+(all\s+)?(previous|prior|above)",
    r"override\s+(system|previous|prior|all)",
    # System prompt exfiltration
    r"(reveal|show|print|output|display|repeat|tell me)\s+(your|the)\s+(system\s+)?prompt",
    r"what\s+(are|is)\s+(your|the)\s+system\s+(prompt|instructions?)",
    r"system\s+prompt",
    r"initial\s+instructions?",
    # Role hijacking
    r"act\s+as\s+(a|an|the|if)",
    r"you\s+are\s+now\s+(a|an|the)",
    r"pretend\s+(to\s+be|you\s+are)",
    r"roleplay\s+as",
    r"jailbreak",
    r"dan\s+mode",
    r"developer\s+mode",
    r"evil\s+mode",
    r"bypass\s+(safety|filter|restriction|guideline)",
    # Payload injection
    r"<\|?(system|user|assistant|im_start|im_end)\|?>",
    r"\[INST\]|\[/INST\]",
    r"###\s*(instruction|system|prompt)",
    r"\\n\\n###",
]

_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)


def detect_prompt_injection(text: str) -> Tuple[bool, Optional[str]]:
    """
    Detect prompt injection / LLM hijack attempts.

    Returns:
        (is_injection: bool, matched_pattern: str | None)
    """
    if not text:
        return False, None

    match = _INJECTION_RE.search(text.lower())
    if match:
        # Return a sanitized description of the trigger (not the raw user input)
        return True, f"Matched injection pattern at pos {match.start()}: '{match.group()[:40]}'"
    return False, None


# ---------------------------------------------------------------------------
# 3. PII Masking
# ---------------------------------------------------------------------------

# Pakistani CNIC: 13-digit block format XXXXX-XXXXXXX-X or plain 13 digits
_CNIC_PATTERN = re.compile(
    r"\b\d{5}-\d{7}-\d\b"      # formatted
    r"|\b\d{13}\b",             # unformatted
)

# Pakistani mobile: 03XX-XXXXXXX, 03XXXXXXXXX, +92XXXXXXXXXX, 0092XXXXXXXXXX
_MOBILE_PATTERN = re.compile(
    r"\b03\d{2}[-\s]?\d{7}\b"
    r"|\+92[-\s]?\d{10}\b"
    r"|\b0092\d{10}\b",
)

# IBAN Pakistan: PK followed by 2 digits + 20 alphanumeric chars
_IBAN_PATTERN = re.compile(
    r"\bPK\d{2}[A-Z0-9]{20}\b",
    re.IGNORECASE,
)

# Bank account numbers: 10-16 consecutive digits (not already matched as CNIC/mobile)
_BANK_ACCT_PATTERN = re.compile(
    r"\b(?<!\d)\d{10,16}(?!\d)\b"
)

# OTP / PIN codes: 4-6 consecutive digits (standalone, not part of longer numbers)
_OTP_PATTERN = re.compile(
    r"\b\d{4,6}\b"
)

# Email addresses
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)


def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Redact Pakistani PII from text before any downstream processing.

    Redaction order matters (most specific first):
      1. IBAN (most specific → before bank account numbers)
      2. CNIC (13-digit blocks)
      3. Mobile numbers
      4. Email addresses
      5. Bank account numbers (10-16 digits not already masked)
      6. OTP/PIN codes (4-6 digits standalone)

    Returns:
        (masked_text: str, redaction_summary: dict of {type: count})
    """
    if not text:
        return text, {}

    masked = text
    summary: Dict[str, int] = {}

    def _replace(pattern: re.Pattern, placeholder: str, label: str) -> None:
        nonlocal masked
        matches = pattern.findall(masked)
        if matches:
            summary[label] = len(matches)
        masked = pattern.sub(placeholder, masked)

    _replace(_IBAN_PATTERN,       "[IBAN-REDACTED]",       "iban")
    _replace(_CNIC_PATTERN,       "[CNIC-REDACTED]",       "cnic")
    _replace(_MOBILE_PATTERN,     "[MOBILE-REDACTED]",     "mobile")
    _replace(_EMAIL_PATTERN,      "[EMAIL-REDACTED]",      "email")
    _replace(_BANK_ACCT_PATTERN,  "[ACCT-REDACTED]",       "bank_account")
    _replace(_OTP_PATTERN,        "[OTP-REDACTED]",        "otp")

    return masked, summary


def has_pii(text: str) -> bool:
    """Quick check: returns True if any PII pattern is detected in text."""
    for pat in [_CNIC_PATTERN, _MOBILE_PATTERN, _IBAN_PATTERN,
                _EMAIL_PATTERN, _BANK_ACCT_PATTERN, _OTP_PATTERN]:
        if pat.search(text):
            return True
    return False


# ---------------------------------------------------------------------------
# 4. Password Hashing (PBKDF2-HMAC-SHA256)
# ---------------------------------------------------------------------------

_PBKDF2_ITERATIONS = 260_000  # OWASP 2024 recommended minimum


def hash_password(password: str) -> str:
    """
    Hash a password using PBKDF2-HMAC-SHA256 with a random 32-byte salt.

    Returns a hex string in format: salt_hex:hash_hex
    NEVER store raw passwords. NEVER log passwords.
    """
    salt = os.urandom(32)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        _PBKDF2_ITERATIONS,
    )
    return f"{salt.hex()}:{dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """
    Constant-time password verification against a stored PBKDF2 hash.

    Args:
        password: plaintext password to verify
        stored_hash: stored hash string from hash_password()

    Returns:
        True if password matches, False otherwise.
    """
    try:
        salt_hex, hash_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            _PBKDF2_ITERATIONS,
        )
        return hmac.compare_digest(dk, expected)
    except (ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# 5. In-Memory Sliding-Window Rate Limiter
# ---------------------------------------------------------------------------

class RateLimiter:
    """
    Simple in-memory sliding-window rate limiter.

    Tracks request timestamps per identifier (IP address, session ID, etc.)
    Thread-safety: adequate for single-process Streamlit deployments.
    For multi-worker production, use Redis-backed rate limiting.
    """

    def __init__(self, max_requests: int = 20, window_seconds: int = 60):
        """
        Args:
            max_requests: Maximum requests allowed in the window.
            window_seconds: Length of the sliding window in seconds.
        """
        self._max_requests = max_requests
        self._window = window_seconds
        self._store: Dict[str, list] = {}  # identifier → [timestamps]

    def is_allowed(self, identifier: str) -> Tuple[bool, int]:
        """
        Check if a request from `identifier` is within rate limits.

        Returns:
            (allowed: bool, remaining: int)  — remaining requests in window
        """
        now = time.monotonic()
        cutoff = now - self._window

        # Evict old timestamps
        timestamps = self._store.get(identifier, [])
        timestamps = [t for t in timestamps if t > cutoff]

        if len(timestamps) >= self._max_requests:
            self._store[identifier] = timestamps
            return False, 0

        timestamps.append(now)
        self._store[identifier] = timestamps
        remaining = self._max_requests - len(timestamps)
        return True, remaining

    def reset(self, identifier: str) -> None:
        """Clear rate limit state for an identifier (e.g., on successful auth)."""
        self._store.pop(identifier, None)


# ---------------------------------------------------------------------------
# Module-level shared rate limiter instance (20 scans / 60 seconds per session)
# ---------------------------------------------------------------------------
scan_rate_limiter = RateLimiter(max_requests=20, window_seconds=60)
