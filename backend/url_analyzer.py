"""
backend/url_analyzer.py
Deterministic phishing URL & link analyzer for Pakistan-specific threats.

Fixes applied (Testing & CV Review M2):
  - Extracts bare domains of ANY TLD (not only suspicious ones)
  - Token-based brand matching: splits hostname on '.' and '-' before comparing
    (prevents captainpizza.com matching 'pta', sofiaflowers.com matching 'fia')
  - Detects decimal and hex IP addresses
  - Non-ASCII / punycode / Cyrillic lookalike hostnames flagged
  - github.com and other user-content hosts removed from whitelist
  - Whitelist only matches exact registered domain + official subdomains
"""

import re
import urllib.parse
import unicodedata
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co", "is.gd",
    "buff.ly", "adf.ly", "rb.gy", "cutt.ly", "shorturl.at", "tiny.cc",
    "lnkd.in", "dlvr.it", "ift.tt", "fb.me", "youtu.be",
}

SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".click", ".tk", ".zip", ".ml", ".ga", ".cf",
    ".pw", ".cc", ".live", ".site", ".shop", ".online", ".info",
    ".biz", ".link", ".vip", ".win", ".loan", ".work", ".review",
    ".bid", ".trade", ".racing", ".party", ".science",
}

# Whitelist — exact registered domain only (no github, no user-content hosts)
# H2/M2 fix: github.com removed (attacker can host payload there)
LEGIT_DOMAINS = {
    "jazzcash.com.pk", "easypaisa.com.pk", "hbl.com", "ubl.com.pk",
    "meezanbank.com", "bankalfalah.com", "mcb.com.pk", "bop.com.pk",
    "soneri.com", "jsbl.com", "askari.com.pk", "finca.pk",
    "bisp.gov.pk", "ehsaas.gov.pk", "nadra.gov.pk", "pta.gov.pk",
    "fia.gov.pk", "fbr.gov.pk", "sbp.org.pk", "pmdu.gov.pk",
    "ptcl.com.pk", "jazz.com.pk", "telenor.com.pk", "ufone.com",
    "zong.com.pk", "scom.com.pk", "daraz.pk",
    "play.google.com", "apps.apple.com",
    "streamlit.io", "share.streamlit.io",
}

# M2 FIX: Brand tokens — matched against individual hostname tokens (split on . and -)
# This prevents 'captainpizza.com' from hitting 'pta', 'sofiaflowers.com' from 'fia'
BANKING_BRAND_TOKENS = {
    "jazzcash", "jazzkas", "easypaisa", "meezan", "alfalah",
    "hbl", "ubl", "mcb", "bop", "bisp", "ehsaas",
    "nadra", "sbp", "fbr", "pmdu",
    "telenor", "ufone", "zong", "ptcl", "scom",
    # Common lookalike variants
    "jazz-cash", "easy-paisa", "jaz-cash",
}

# Decimal IP pattern  (e.g. http://3232235777/ — decimal encoding of 192.168.1.1)
_DECIMAL_IP = re.compile(r"^(\d{8,10})$")
# Standard IPv4
_IPV4 = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
# Hex IP  (e.g. 0xC0A80101)
_HEX_IP = re.compile(r"^0x[0-9a-fA-F]{8}$")

# URL extraction — grabs http(s)://, www., and bare hostnames ending in known TLD
_URL_EXTRACT_PAT = re.compile(
    r'https?://[^\s<>"\']+'
    r'|www\.[^\s<>"\']+'
    r'|(?<![/@\w])[a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+'
    r'(?:[/\?][^\s<>"\']*)?',
    re.IGNORECASE,
)

# Non-ASCII characters in hostname (Cyrillic / IDN lookalikes)
_NON_ASCII = re.compile(r'[^\x00-\x7F]')


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------

def analyze_url(url: str) -> Dict:
    """Analyze a single URL for phishing indicators."""
    if not url:
        return _empty_result(url)

    raw = url.strip()
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw

    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return _empty_result(url, ["URL parse error"])

    hostname = (parsed.hostname or "").lower().strip()
    flags: List[str] = []
    score = 0.0

    # --- Whitelist check ---
    if _is_whitelisted(hostname):
        return {
            "url": url,
            "risk_score": 0.0,
            "risk_level": "SAFE",
            "is_https": parsed.scheme == "https",
            "flags": ["✅ Verified legitimate Pakistani financial/gov domain"],
            "is_whitelisted": True,
            "hostname": hostname,
        }

    # 1. HTTP (not HTTPS)
    if parsed.scheme == "http":
        flags.append("🔓 Unencrypted HTTP link (no SSL)")
        score += 10.0

    # 2. Standard IPv4
    if _IPV4.match(hostname):
        flags.append("🖥️ IP address URL — hides real domain")
        score += 30.0

    # 3. Decimal IP encoding  (M2 fix)
    if _DECIMAL_IP.match(hostname):
        flags.append("🖥️ Decimal-encoded IP address — phishing obfuscation")
        score += 30.0

    # 4. Hex IP  (M2 fix)
    if _HEX_IP.match(hostname):
        flags.append("🖥️ Hex-encoded IP address — phishing obfuscation")
        score += 30.0

    # 5. URL shortener
    if _is_shortener(hostname):
        flags.append(f"🔀 URL shortener: {hostname}")
        score += 20.0

    # 6. Suspicious TLD
    tld = _get_tld(hostname)
    if tld in SUSPICIOUS_TLDS:
        flags.append(f"⚠️ Suspicious TLD: {tld}")
        score += 25.0

    # 7. Excessive subdomains (> 3 dots)
    if hostname.count(".") >= 4:
        flags.append(f"🌐 Excessive subdomains ({hostname.count('.')} levels) — masking")
        score += 15.0

    # 8. Non-ASCII / IDN / Cyrillic lookalike  (M2 fix)
    try:
        hostname.encode("ascii")
    except UnicodeEncodeError:
        flags.append("🔤 Non-ASCII hostname — possible lookalike/IDN attack")
        score += 25.0

    # 9. Punycode (xn--)
    if "xn--" in hostname:
        flags.append("🔤 Punycode/IDN domain — possible lookalike attack")
        score += 20.0

    # 10. Token-based brand spoofing  (M2 fix — no more substring false positives)
    brand_hits = _check_brand_tokens(hostname)
    if brand_hits:
        flags.append(f"🏦 Brand spoofing: '{', '.join(brand_hits)}' in fake domain")
        score += 35.0

    # 11. Long URL
    if len(raw) > 100:
        flags.append(f"📏 Long URL ({len(raw)} chars) — obfuscation")
        score += 8.0

    # 12. Credential params in query string
    query = (parsed.query or "").lower()
    if any(kw in query for kw in ["cnic", "pin", "otp", "password", "account"]):
        flags.append("🔑 URL query requests credential data (CNIC/OTP/PIN)")
        score += 20.0

    # 13. Numeric subdomain prefix (IP-like)
    if re.search(r"\d{1,3}-\d{1,3}", hostname):
        flags.append("🔢 IP-like numeric subdomain — phishing obfuscation")
        score += 10.0

    score = min(score, 100.0)

    if not flags:
        flags.append("ℹ️ No specific phishing indicators detected")

    return {
        "url": url,
        "risk_score": round(score, 2),
        "risk_level": _score_to_level(score),
        "is_https": parsed.scheme == "https",
        "flags": flags,
        "is_whitelisted": False,
        "hostname": hostname,
    }


def analyze_text_urls(text: str) -> Dict:
    """Extract all URLs from text and analyze each one."""
    clean_urls = [m.group(0) for m in _URL_EXTRACT_PAT.finditer(text)]

    if not clean_urls:
        return {
            "urls_found": [],
            "url_results": [],
            "max_url_risk_score": 0.0,
            "max_risk_level": "SAFE",
            "any_suspicious": False,
        }

    results = [analyze_url(u) for u in clean_urls]
    max_score = max(r["risk_score"] for r in results)

    return {
        "urls_found": clean_urls,
        "url_results": results,
        "max_url_risk_score": round(max_score, 2),
        "max_risk_level": _score_to_level(max_score),
        "any_suspicious": max_score >= 25.0,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_whitelisted(hostname: str) -> bool:
    """Exact registered-domain match only (no user-content hosts)."""
    if not hostname:
        return False
    hostname = hostname.lower()
    if hostname in LEGIT_DOMAINS:
        return True
    # Allow official subdomains (e.g. mobile.hbl.com → hbl.com)
    for legit in LEGIT_DOMAINS:
        if hostname.endswith("." + legit):
            return True
    return False


def _is_shortener(hostname: str) -> bool:
    hostname = hostname.lower()
    return hostname in URL_SHORTENERS


def _get_tld(hostname: str) -> str:
    if not hostname:
        return ""
    parts = hostname.split(".")
    return ("." + parts[-1].lower()) if len(parts) >= 2 else ""


def _get_hostname_tokens(hostname: str) -> List[str]:
    """
    M2 FIX: Split hostname into tokens on '.' and '-' for brand matching.
    'jazzcash-secure.top' → ['jazzcash', 'secure', 'top']
    'captainpizza.com' → ['captainpizza', 'com']  (no 'pta' match)
    """
    tokens = set()
    for part in hostname.split("."):
        for sub in part.split("-"):
            if sub:
                tokens.add(sub.lower())
    return list(tokens)


def _check_brand_tokens(hostname: str) -> List[str]:
    """Return brand keywords found as WHOLE tokens in hostname."""
    tokens = set(_get_hostname_tokens(hostname))
    hits = []
    for brand in BANKING_BRAND_TOKENS:
        # Brand may itself contain '-'; treat it as a whole token group
        brand_tokens = set(t for t in re.split(r'[\.\-]', brand) if t)
        if brand_tokens.issubset(tokens):
            hits.append(brand)
    return hits


def _score_to_level(score: float) -> str:
    if score >= 70:
        return "CRITICAL"
    elif score >= 45:
        return "HIGH"
    elif score >= 20:
        return "MEDIUM"
    elif score > 0:
        return "LOW"
    return "SAFE"


def _empty_result(url: str, flags: Optional[List[str]] = None) -> Dict:
    return {
        "url": url, "risk_score": 0.0, "risk_level": "SAFE",
        "is_https": False,
        "flags": flags or ["ℹ️ No URL to analyze"],
        "is_whitelisted": False, "hostname": "",
    }
