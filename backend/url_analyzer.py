"""
backend/url_analyzer.py
Deterministic phishing URL & link analyzer for Pakistan-specific threats.

No external API calls — all analysis is local and zero-latency.
"""

import re
import urllib.parse
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

# Known URL shorteners
URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co", "is.gd",
    "buff.ly", "adf.ly", "rb.gy", "cutt.ly", "shorturl.at", "tiny.cc",
    "lnkd.in", "dlvr.it", "ift.tt", "fb.me", "youtu.be",
}

# Suspicious TLDs heavily abused in Pakistan SMS scams
SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".click", ".tk", ".zip", ".ml", ".ga", ".cf",
    ".pw", ".cc", ".live", ".site", ".shop", ".online", ".info",
    ".biz", ".link", ".vip", ".win", ".loan", ".work", ".review",
    ".bid", ".trade", ".racing", ".party", ".science",
}

# Legitimate Pakistani financial/gov domains (whitelist)
LEGIT_DOMAINS = {
    "jazzcash.com.pk", "easypaisa.com.pk", "hbl.com", "ubl.com.pk",
    "meezanbank.com", "bankalfalah.com", "mcb.com.pk", "bop.com.pk",
    "soneri.com", "jsbl.com", "askari.com.pk", "finca.pk",
    "bisp.gov.pk", "ehsaas.gov.pk", "nadra.gov.pk", "pta.gov.pk",
    "fia.gov.pk", "fbr.gov.pk", "sbp.org.pk", "pmdu.gov.pk",
    "ptcl.com.pk", "jazz.com.pk", "telenor.com.pk", "ufone.com",
    "zong.com.pk", "scom.com.pk", "daraz.pk", "play.google.com",
    "apps.apple.com", "github.com", "streamlit.io",
}

# Banking/wallet brand keywords that scammers spoof in domain names
BANKING_KEYWORDS = [
    "jazzcash", "jazzkas", "jazz-cash", "easypaisa", "easy-paisa",
    "easyp4isa", "hbl", "ubl", "meezan", "alfalah", "mcb", "bop",
    "bisp", "ehsaas", "nadra", "pta", "fia", "fbr", "sbp", "pmdu",
    "telenor", "ufone", "zong", "ptcl", "scom",
]

# IP address URL pattern (phishing often uses raw IPs)
_IP_URL_PATTERN = re.compile(
    r"https?://(\d{1,3}\.){3}\d{1,3}[/:]?"
)

# Punycode / IDN pattern (internationalized domain lookalikes)
_PUNYCODE_PATTERN = re.compile(r"xn--", re.IGNORECASE)

# URL extraction pattern — uses finditer internally for full match strings
_URL_EXTRACT_PAT = (
    r'https?://[^\s<>"\']+'
    r'|www\.[^\s<>"\']+'
    r'|(?<![/@\w])[a-zA-Z0-9\-]+\.(xyz|top|click|tk|zip|ml|ga|cf|pw|cc|live|site|shop|online|info|biz)'
    r'(?:[/\?][^\s<>"\']*)?'
)
_URL_EXTRACT = re.compile(_URL_EXTRACT_PAT, re.IGNORECASE)


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------

def analyze_url(url: str) -> Dict:
    """
    Analyze a single URL for phishing indicators.

    Returns dict:
        url (str), risk_score (0-100 float), risk_level (str),
        is_https (bool), flags (list[str]), is_whitelisted (bool)
    """
    if not url:
        return _empty_result(url)

    # Normalize — add scheme if missing
    raw = url.strip()
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw

    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return _empty_result(url, ["URL parse error"])

    hostname = (parsed.hostname or "").lower()
    full_url_lower = raw.lower()
    flags: List[str] = []
    score = 0.0

    # --- Whitelist check first ---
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

    # 1. HTTP (not HTTPS) — base penalty
    if parsed.scheme == "http":
        flags.append("🔓 Unencrypted HTTP link (no SSL)")
        score += 10.0

    # 2. IP-literal URL
    if _IP_URL_PATTERN.match(raw):
        flags.append("🖥️ IP address URL (hides real domain)")
        score += 30.0

    # 3. URL shortener
    if _is_shortener(hostname):
        flags.append(f"🔀 URL shortener detected ({hostname})")
        score += 20.0

    # 4. Suspicious TLD
    tld = _get_tld(hostname)
    if tld in SUSPICIOUS_TLDS:
        flags.append(f"⚠️ Suspicious TLD: {tld} (commonly used in scams)")
        score += 25.0

    # 5. Excessive subdomains (> 3 levels)
    subdomain_count = hostname.count(".")
    if subdomain_count >= 4:
        flags.append(f"🌐 Excessive subdomains ({subdomain_count} levels) — domain masking")
        score += 15.0

    # 6. Punycode / IDN lookalike
    if _PUNYCODE_PATTERN.search(hostname):
        flags.append("🔤 Punycode/IDN domain — possible lookalike attack")
        score += 20.0

    # 7. Banking/wallet brand keyword in non-legitimate domain
    brand_hits = _check_brand_spoofing(hostname)
    if brand_hits:
        flags.append(f"🏦 Brand spoofing detected: '{', '.join(brand_hits)}' in fake domain")
        score += 35.0

    # 8. Very long URL (obfuscation)
    if len(raw) > 100:
        flags.append(f"📏 Unusually long URL ({len(raw)} chars) — possible obfuscation")
        score += 8.0

    # 9. Suspicious query parameters (asking for CNIC/PIN/OTP)
    query_lower = (parsed.query or "").lower()
    if any(kw in query_lower for kw in ["cnic", "pin", "otp", "password", "account"]):
        flags.append("🔑 URL query string requests credential data (CNIC/PIN/OTP)")
        score += 20.0

    # 10. Numeric subdomain prefix (e.g. 192-168.hbl-verify.xyz)
    if re.search(r"\d{1,3}-\d{1,3}", hostname):
        flags.append("🔢 IP-like numeric subdomain — phishing obfuscation")
        score += 10.0

    score = min(score, 100.0)
    risk_level = _score_to_level(score)

    if not flags:
        flags.append("ℹ️ No specific phishing indicators detected")

    return {
        "url": url,
        "risk_score": round(score, 2),
        "risk_level": risk_level,
        "is_https": parsed.scheme == "https",
        "flags": flags,
        "is_whitelisted": False,
        "hostname": hostname,
    }


def analyze_text_urls(text: str) -> Dict:
    """
    Extract all URLs from text and analyze each one.

    Returns dict:
        urls_found (list[str]), url_results (list[dict]),
        max_url_risk_score (float), max_risk_level (str),
        any_suspicious (bool)
    """
    clean_urls = [m.group(0) for m in _URL_EXTRACT.finditer(text)]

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
        "any_suspicious": max_score >= 30.0,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_whitelisted(hostname: str) -> bool:
    """Check if hostname or its parent is on the legitimate domain whitelist."""
    if not hostname:
        return False
    hostname = hostname.lower()
    if hostname in LEGIT_DOMAINS:
        return True
    # Check suffix match (e.g. mail.hbl.com → hbl.com)
    for legit in LEGIT_DOMAINS:
        if hostname.endswith("." + legit):
            return True
    return False


def _is_shortener(hostname: str) -> bool:
    hostname = hostname.lower()
    return hostname in URL_SHORTENERS or any(
        hostname.endswith("." + s) for s in URL_SHORTENERS
    )


def _get_tld(hostname: str) -> str:
    """Return the TLD (last dot-segment) of a hostname."""
    if not hostname:
        return ""
    parts = hostname.split(".")
    if len(parts) >= 2:
        return "." + parts[-1].lower()
    return ""


def _check_brand_spoofing(hostname: str) -> List[str]:
    """Return list of banking brand keywords found in hostname."""
    hits = []
    for kw in BANKING_KEYWORDS:
        if kw in hostname:
            hits.append(kw)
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
    else:
        return "SAFE"


def _empty_result(url: str, flags: Optional[List[str]] = None) -> Dict:
    return {
        "url": url,
        "risk_score": 0.0,
        "risk_level": "SAFE",
        "is_https": False,
        "flags": flags or ["ℹ️ No URL to analyze"],
        "is_whitelisted": False,
        "hostname": "",
    }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_urls = [
        "http://hbl-verify.xyz/login?pin=1234",
        "https://bit.ly/akXYZ123",
        "http://jazzcash-secure.top/account",
        "https://jazzcash.com.pk/",
        "http://192.168.1.1/bisp",
        "https://easypaisa-pk.click/claim?cnic=12345-1234567-1",
    ]
    for u in test_urls:
        r = analyze_url(u)
        print(f"\n{u}")
        print(f"  Risk: {r['risk_level']} ({r['risk_score']})")
        for f in r["flags"]:
            print(f"  {f}")
