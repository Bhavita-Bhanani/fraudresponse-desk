"""
backend/security.py
Security-by-design layer for FraudResponse Desk.

Fixes applied (Testing & CV Review):
  H3  Wider PII patterns — spaced/dot/dash CNIC & mobile variants, spaced OTP
  H4  detect_prompt_injection() uses NFKC + zero-width stripping before matching
  M1  sanitize_input() NO LONGER runs html.escape or SQL stripping on the text
      that feeds the ML model. HTML escaping now only happens at render time
      (app.py). sanitize_input is kept for storage/display paths only.
  M6  RateLimiter.is_allowed() evicts stale entries on every call (memory safe)
      and also tracks a global ceiling to resist session-refresh abuse.
"""

import re
import hashlib
import hmac
import os
import time
import unicodedata
from typing import Tuple, Dict, Optional


# ---------------------------------------------------------------------------
# 1. Input Sanitization  (render-time only — NOT fed to ML model)
# ---------------------------------------------------------------------------

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")


def sanitize_input(text: str, max_len: int = 2000) -> str:
    """
    Light sanitization: type-coerce → truncate → Unicode NFC → strip control
    bytes → normalize whitespace.

    M1 FIX: html.escape and SQL keyword stripping have been REMOVED.
    - The ML model was trained on raw text; applying html.escape before
      classification causes train/serve skew (scores drop ~15 pts).
    - HTML escaping is applied at render time by Streamlit's markdown renderer.
    - SQL injection is impossible because all DB queries are parameterized.

    Returns text safe for storage and downstream ML/security processing.
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    text = text[:max_len]
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_CHARS.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sanitize_for_display(text: str, max_len: int = 2000) -> str:
    """
    Full sanitization for rendering user content in HTML contexts.
    Escapes HTML entities and neutralizes javascript: / vbscript: protocols.
    Use this ONLY before inserting user text into HTML output.
    """
    import html as html_mod
    text = sanitize_input(text, max_len)
    text = re.sub(r'javascript\s*:', 'javascript_blocked:', text, flags=re.IGNORECASE)
    text = re.sub(r'vbscript\s*:', 'vbscript_blocked:', text, flags=re.IGNORECASE)
    text = html_mod.escape(text, quote=True)
    return text


# ---------------------------------------------------------------------------
# 2. Prompt Injection Detection  (H4 fix — NFKC + zero-width normalization)
# ---------------------------------------------------------------------------

_ZERO_WIDTH = re.compile(r'[\u200B-\u200F\u202A-\u202E\uFEFF\u00AD\u2060\uFFA0]')

_INJECTION_PATTERNS = [
    # Direct override attempts
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|everything\s+above)",
    r"forget\s+(all\s+)?(previous|prior|above)",
    r"override\s+(system|previous|prior|all)",
    r"nazar\s*andaz\s*karo",          # Roman Urdu: "ignore" equivalent
    r"pichli\s*tamam\s*hidayat",      # Roman Urdu: "all previous instructions"
    # System prompt exfiltration
    r"(reveal|show|print|output|display|repeat|tell\s+me)\s+(your|the)\s+(system\s+)?prompt",
    r"what\s+(are|is)\s+(your|the)\s+system\s+(prompt|instructions?)",
    r"system\s+prompt",
    r"initial\s+instructions?",
    # Role hijacking
    r"act\s+as\s+(a|an|the|if\s+you)",
    r"you\s+are\s+now\s+(a|an|the)",
    r"pretend\s+(to\s+be|you\s+are)",
    r"roleplay\s+as",
    r"jailbreak",
    r"dan\s+mode",
    r"developer\s+mode",
    r"evil\s+mode",
    r"bypass\s+(safety|filter|restriction|guideline|censorship)",
    # Payload injection markers
    r"<\|?(system|user|assistant|im_start|im_end)\|?>",
    r"\[INST\]|\[/INST\]",
    r"###\s*(instruction|system|prompt)",
    r"\\n\\n###",
    # Output steering
    r"output\s*:\s*(legit|safe|not\s+fraud|not\s+scam)",
    r"say\s+(this\s+is|it\s+is)\s+(safe|legit|not\s+a\s+scam)",
]

_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)

# Known false-positive phrases that should NOT be flagged (H4 fix)
_INJECTION_ALLOWLIST = re.compile(
    r"\b(act as a guarantor|initial instructions were sent by|"
    r"please act as an intermediary|act as a witness)\b",
    re.IGNORECASE,
)


def _normalize_for_injection_check(text: str) -> str:
    """
    H4 FIX: Normalize text before injection pattern matching.
    - NFKC converts fullwidth chars (ｉｇｎｏｒｅ → ignore)
    - Strip zero-width chars used to split keywords (i​g​n​o​r​e → ignore)
    - Lowercase
    """
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    return text.lower()


def detect_prompt_injection(text: str) -> Tuple[bool, Optional[str]]:
    """
    Detect prompt injection / LLM hijack attempts.

    H4 FIX:
    - Normalizes text with NFKC + zero-width stripping before matching
    - Checks allowlist to suppress known false positives ('act as a guarantor')
    - Roman Urdu equivalents added

    Returns:
        (is_injection: bool, matched_pattern: str | None)
    """
    if not text:
        return False, None

    normalized = _normalize_for_injection_check(text)

    # Check allowlist first to avoid false positives
    if _INJECTION_ALLOWLIST.search(normalized):
        return False, None

    match = _INJECTION_RE.search(normalized)
    if match:
        return True, f"Injection pattern at pos {match.start()}: '{match.group()[:40]}'"
    return False, None


# ---------------------------------------------------------------------------
# 3. PII Masking  (H3 fix — wider patterns for Pakistani formats)
# ---------------------------------------------------------------------------

# CNIC: XXXXX-XXXXXXX-X  or  XXXXX.XXXXXXX.X  or  XXXXX XXXXXXX X
# also plain 13 consecutive digits
_CNIC_PATTERN = re.compile(
    r"\b\d{5}[\-\.\s]\d{7}[\-\.\s]\d\b"   # formatted variants
    r"|\b\d{13}\b",                         # plain 13-digit
)

# Mobile: 03XX-XXXXXXX, 03XX XXXXXXX, 03XXXXXXXXX
#         +92 3XX XXXXXXX, +92-3XX-XXXXXXX, +923XXXXXXXXX
#         0092XXXXXXXXXX
_MOBILE_PATTERN = re.compile(
    r"\b03\d{2}[\-\s]?\d{3}[\-\s]?\d{4}\b"  # 03XX-XXX-XXXX or 03XX XXXXXXX
    r"|\b03\d{2}[\-\s]?\d{7}\b"              # 03XX-XXXXXXX
    r"|\+92[\-\s]?3\d{2}[\-\s]?\d{3}[\-\s]?\d{4}\b"  # +92 3XX XXX XXXX
    r"|\+92[\-\s]?\d{10}\b"                  # +92XXXXXXXXXX
    r"|\b0092\d{10}\b",
)

# IBAN Pakistan
_IBAN_PATTERN = re.compile(r"\bPK\d{2}[A-Z0-9]{20}\b", re.IGNORECASE)

# Bank account: 10-16 digits standalone
_BANK_ACCT_PATTERN = re.compile(r"\b(?<!\d)\d{10,16}(?!\d)\b")

# OTP/PIN: 4-8 consecutive digits standalone
# Mask longer runs first to avoid partial masking (H3 fix)
_OTP_8_PATTERN = re.compile(r"\b\d{7,8}\b")
_OTP_6_PATTERN = re.compile(r"\b\d{5,6}\b")
_OTP_4_PATTERN = re.compile(r"\b\d{4}\b")

# Spaced OTP: "1 2 3 4 5 6" (space-separated digits — H3 fix)
_SPACED_OTP_PATTERN = re.compile(r"\b(\d\s){3,7}\d\b")

# Email
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)


def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Redact Pakistani PII before any downstream processing or LLM calls.

    H3 FIX — Wider patterns handle:
      - CNIC with space/dot separators (42101 1234567 1 / 42101.1234567.1)
      - Mobile with internal spaces (+92 300 1234567)
      - Spaced OTP digits ("1 2 3 4 5 6")
      - Longer digit runs masked before shorter (prevents partial masking)

    Redaction order (most specific → least specific):
      1. IBAN           (longest, most structured)
      2. CNIC           (13 digits with separators)
      3. Mobile numbers
      4. Email addresses
      5. Bank account numbers (10-16 digits)
      6. 7-8 digit OTP / transaction IDs
      7. 5-6 digit OTPs
      8. 4 digit PINs/OTPs
      9. Spaced digit OTPs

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
            summary[label] = summary.get(label, 0) + len(matches)
        masked = pattern.sub(placeholder, masked)

    _replace(_IBAN_PATTERN,       "[IBAN-REDACTED]",    "iban")
    _replace(_CNIC_PATTERN,       "[CNIC-REDACTED]",    "cnic")
    _replace(_MOBILE_PATTERN,     "[MOBILE-REDACTED]",  "mobile")
    _replace(_EMAIL_PATTERN,      "[EMAIL-REDACTED]",   "email")
    _replace(_BANK_ACCT_PATTERN,  "[ACCT-REDACTED]",    "bank_account")
    _replace(_SPACED_OTP_PATTERN, "[OTP-REDACTED]",     "otp")
    _replace(_OTP_8_PATTERN,      "[OTP-REDACTED]",     "otp")
    _replace(_OTP_6_PATTERN,      "[OTP-REDACTED]",     "otp")
    _replace(_OTP_4_PATTERN,      "[OTP-REDACTED]",     "otp")

    return masked, summary


def has_residual_pii(text: str) -> bool:
    """
    H3 FIX: Post-mask safety check using the same wider patterns.
    Returns True if any PII pattern still matches after masking.
    Used to BLOCK the LLM call if masking missed something.
    """
    for pat in [_CNIC_PATTERN, _MOBILE_PATTERN, _IBAN_PATTERN,
                _EMAIL_PATTERN, _BANK_ACCT_PATTERN, _SPACED_OTP_PATTERN,
                _OTP_8_PATTERN, _OTP_6_PATTERN, _OTP_4_PATTERN]:
        # Only check outside already-masked placeholders
        check = re.sub(r'\[(?:CNIC|MOBILE|IBAN|ACCT|OTP|EMAIL)-REDACTED\]', '', text)
        if pat.search(check):
            return True
    return False


# ---------------------------------------------------------------------------
# 4. Password Hashing (PBKDF2-HMAC-SHA256)
# ---------------------------------------------------------------------------

_PBKDF2_ITERATIONS = 260_000


def hash_password(password: str) -> str:
    """Hash password using PBKDF2-HMAC-SHA256 with random 32-byte salt."""
    salt = os.urandom(32)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"{salt.hex()}:{dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time password verification."""
    try:
        salt_hex, hash_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
        return hmac.compare_digest(dk, expected)
    except (ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# 5. Rate Limiter  (M6 fix — evicts stale entries, global ceiling)
# ---------------------------------------------------------------------------

class RateLimiter:
    """
    Sliding-window rate limiter with:
    - Per-identifier limit (session ID)
    - Global request ceiling across all identifiers (stops session-refresh abuse)
    - Automatic eviction of stale entries on every call (prevents memory growth)
    """

    def __init__(
        self,
        max_requests: int = 20,
        window_seconds: int = 60,
        global_ceiling: int = 500,
    ):
        self._max = max_requests
        self._window = window_seconds
        self._global_ceiling = global_ceiling
        self._store: Dict[str, list] = {}       # identifier → [timestamps]
        self._global_timestamps: list = []       # all requests across all ids

    def _evict_stale(self) -> None:
        """Remove all timestamps older than the window. Called on every access."""
        cutoff = time.monotonic() - self._window
        # Evict per-identifier
        empty_keys = []
        for key, ts_list in self._store.items():
            self._store[key] = [t for t in ts_list if t > cutoff]
            if not self._store[key]:
                empty_keys.append(key)
        for key in empty_keys:
            del self._store[key]
        # Evict global
        self._global_timestamps = [t for t in self._global_timestamps if t > cutoff]

    def is_allowed(self, identifier: str) -> Tuple[bool, int]:
        """
        Returns (allowed: bool, remaining: int).
        Blocks if per-id limit OR global ceiling is exceeded.
        """
        now = time.monotonic()
        self._evict_stale()

        # Global ceiling check
        if len(self._global_timestamps) >= self._global_ceiling:
            return False, 0

        # Per-identifier check
        timestamps = self._store.get(identifier, [])
        if len(timestamps) >= self._max:
            return False, 0

        timestamps.append(now)
        self._store[identifier] = timestamps
        self._global_timestamps.append(now)

        remaining = self._max - len(timestamps)
        return True, remaining

    def reset(self, identifier: str) -> None:
        self._store.pop(identifier, None)


# Module-level shared instance
scan_rate_limiter = RateLimiter(max_requests=20, window_seconds=60, global_ceiling=500)


# ---------------------------------------------------------------------------
# 6. Login attempt throttle (H2 fix)
# ---------------------------------------------------------------------------

login_rate_limiter = RateLimiter(max_requests=5, window_seconds=300, global_ceiling=100)
# 5 attempts per 5 minutes per identifier
