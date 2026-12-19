"""
ml/preprocess.py
Multilingual text preprocessing for English, Urdu script, and Roman Urdu.
Handles common Pakistani scam message patterns.
"""

import re
import unicodedata
from typing import Tuple, Dict, List


# ---------------------------------------------------------------------------
# Roman Urdu normalization mappings (common spelling variants → canonical)
# ---------------------------------------------------------------------------
ROMAN_UR_NORMALIZATIONS: Dict[str, str] = {
    r"\bkhata\b": "account",
    r"\bkhate\b": "account",
    r"\batasdeeq\b": "verify",
    r"\btasdeeq\b": "verify",
    r"\btasdeek\b": "verify",
    r"\bband\b": "blocked",
    r"\bband\b": "blocked",
    r"\binaim\b": "reward",
    r"\binam\b": "reward",
    r"\bfauri\b": "urgent",
    r"\bfouri\b": "urgent",
    r"\bturant\b": "urgent",
    r"\babhi\b": "immediately",
    r"\bdarj\b": "registered",
    r"\bOTP\b": "otp",
    r"\bpin\b": "pin",
    r"\bsim\b": "sim",
    r"\bnumber\b": "number",
    r"\bnumbr\b": "number",
    r"\brupay\b": "rupees",
    r"\brupee\b": "rupees",
    r"\bpkr\b": "pkr",
    r"\bpaysment\b": "payment",
    r"\bpaisement\b": "payment",
    r"\bhazaar\b": "thousand",
    r"\blakh\b": "lakh",
    r"\bjaldi\b": "hurry",
    r"\bwarna\b": "otherwise",
    r"\bblocked\b": "blocked",
    r"\bblock\b": "blocked",
    r"\bfreeze\b": "freeze",
    r"\bsuspend\b": "suspended",
    r"\bsuspended\b": "suspended",
}

# ---------------------------------------------------------------------------
# Urgency / phishing keywords
# ---------------------------------------------------------------------------
URGENCY_KEYWORDS_EN: List[str] = [
    "urgent", "immediately", "now", "hurry", "expire", "expires", "expired",
    "within", "hours", "minutes", "deadline", "last chance", "final warning",
    "blocked", "suspended", "freeze", "frozen", "disconnected", "terminated",
    "action required", "verify now", "confirm now", "click here", "tap here",
    "claim now", "limited time", "do not delay", "asap",
]

URGENCY_KEYWORDS_UR_ROMAN: List[str] = [
    "fauri", "fouri", "turant", "abhi", "jaldi", "aakhri", "warna", "band",
    "rokna", "khatre", "tasdeeq", "verify", "inaim", "jeeto", "claim",
    "ghante", "minute", "expire", "suspend", "freeze",
]

# OTP / PIN keywords
OTP_KEYWORDS: List[str] = [
    "otp", "one.time", "pin", "password", "passcode", "code", "secret",
    "verification code", "tasdeeq code", "code share", "share.*code",
    "code.*share", "code.*bhejein", "code.*send",
]

# Suspicious financial keywords
FINANCIAL_KEYWORDS: List[str] = [
    "cnic", "account number", "iban", "bank details", "card number",
    "cvv", "expiry", "atm", "debit", "credit", "wallet", "jazzcash",
    "easypaisa", "meezan", "hbl", "ubl", "alfalah", "mcb",
    "bisp", "ehsaas", "kafaalat", "8171",
]

# URL shortener domains
URL_SHORTENERS: List[str] = [
    "bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co",
    "is.gd", "buff.ly", "adf.ly", "rb.gy", "cutt.ly",
]


def extract_urls(text: str) -> List[str]:
    """Extract all URLs from text."""
    url_pattern = re.compile(
        r'https?://[^\s<>"{}|\\^`\[\]]+|'
        r'www\.[^\s<>"{}|\\^`\[\]]+|'
        r'(?<![/@\w])[a-zA-Z0-9\-]+\.(xyz|top|click|tk|zip|ml|ga|cf|pw|cc|info|biz|live|site|online|shop)(?:[/\?][^\s]*)?',
        re.IGNORECASE
    )
    matches = url_pattern.findall(text)
    # findall returns tuples when groups present — flatten to full match strings
    result = []
    for m in re.finditer(
        r'https?://[^\s<>"{}|\\^`\[\]]+|'
        r'www\.[^\s<>"{}|\\^`\[\]]+|'
        r'(?<![/@\w])[a-zA-Z0-9\-]+\.(xyz|top|click|tk|zip|ml|ga|cf|pw|cc|info|biz|live|site|online|shop)(?:[/\?][^\s]*)?',
        text, re.IGNORECASE
    ):
        result.append(m.group(0))
    return result


def count_urgency_tokens(text: str) -> int:
    """Count urgency-indicating tokens in text (multilingual)."""
    text_lower = text.lower()
    count = 0
    for kw in URGENCY_KEYWORDS_EN + URGENCY_KEYWORDS_UR_ROMAN:
        if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
            count += 1
    return count


def has_otp_keyword(text: str) -> bool:
    """Return True if text contains OTP/PIN sharing request patterns."""
    text_lower = text.lower()
    for kw in OTP_KEYWORDS:
        if re.search(kw, text_lower):
            return True
    return False


def count_financial_keywords(text: str) -> int:
    """Count financial/credential-related keywords."""
    text_lower = text.lower()
    count = 0
    for kw in FINANCIAL_KEYWORDS:
        if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
            count += 1
    return count


def uppercase_ratio(text: str) -> float:
    """Return ratio of uppercase letters to total alpha characters."""
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return 0.0
    upper = [c for c in alpha if c.isupper()]
    return len(upper) / len(alpha)


def symbol_ratio(text: str) -> float:
    """Return ratio of non-alphanumeric, non-space characters."""
    if not text:
        return 0.0
    symbols = [c for c in text if not c.isalnum() and not c.isspace()]
    return len(symbols) / len(text)


def digit_density(text: str) -> float:
    """Return ratio of digit characters to total characters."""
    if not text:
        return 0.0
    digits = [c for c in text if c.isdigit()]
    return len(digits) / len(text)


def has_suspicious_tld(text: str) -> bool:
    """Return True if text contains URLs with suspicious TLDs."""
    suspicious_tlds = r'\.(xyz|top|click|tk|zip|ml|ga|cf|pw|cc|live|site|shop|online|info)\b'
    return bool(re.search(suspicious_tlds, text, re.IGNORECASE))


def has_url_shortener(text: str) -> bool:
    """Return True if text contains known URL shortener domains."""
    text_lower = text.lower()
    for shortener in URL_SHORTENERS:
        if shortener in text_lower:
            return True
    return False


def normalize_roman_urdu(text: str) -> str:
    """Normalize common Roman Urdu spelling variants to canonical English equivalents."""
    result = text
    for pattern, replacement in ROMAN_UR_NORMALIZATIONS.items():
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def clean_text(text: str) -> str:
    """
    Full multilingual text cleaning pipeline:
    1. Unicode normalization (NFC)
    2. Remove null/control chars (keep Urdu script range U+0600-U+06FF)
    3. Normalize Roman Urdu variants
    4. Lowercase (ASCII only; preserve Urdu script case-invariant)
    5. Collapse extra whitespace
    """
    if not text or not isinstance(text, str):
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Remove control characters except newlines/tabs; preserve Urdu Unicode block
    text = re.sub(
        r'[^\x09\x0A\x0D\x20-\x7E\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]',
        ' ', text
    )

    # Normalize Roman Urdu
    text = normalize_roman_urdu(text)

    # Lowercase ASCII portion (Urdu script is case-agnostic)
    text = text.lower()

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def extract_numeric_features(raw_text: str) -> Dict[str, float]:
    """
    Extract numeric phishing-signal features from raw (uncleaned) text.
    These complement TF-IDF features in the ML pipeline.

    Returns dict with:
        url_count, suspicious_tld_flag, urgency_score, otp_pin_flag,
        digit_density, uppercase_ratio, symbol_ratio, financial_kw_count,
        url_shortener_flag, text_length
    """
    urls = extract_urls(raw_text)
    return {
        "url_count": float(len(urls)),
        "suspicious_tld_flag": float(has_suspicious_tld(raw_text)),
        "urgency_score": float(count_urgency_tokens(raw_text)),
        "otp_pin_flag": float(has_otp_keyword(raw_text)),
        "digit_density": digit_density(raw_text),
        "uppercase_ratio": uppercase_ratio(raw_text),
        "symbol_ratio": symbol_ratio(raw_text),
        "financial_kw_count": float(count_financial_keywords(raw_text)),
        "url_shortener_flag": float(has_url_shortener(raw_text)),
        "text_length": float(len(raw_text)),
    }


def preprocess_for_tfidf(text: str) -> str:
    """Return cleaned text ready for TF-IDF vectorization."""
    return clean_text(text)


def full_preprocess(raw_text: str) -> Tuple[str, Dict[str, float]]:
    """
    Full preprocessing pipeline.

    Returns:
        (cleaned_text_for_tfidf, numeric_features_dict)
    """
    cleaned = preprocess_for_tfidf(raw_text)
    numeric_feats = extract_numeric_features(raw_text)
    return cleaned, numeric_feats
