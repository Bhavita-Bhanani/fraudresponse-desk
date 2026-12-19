"""
ml/preprocess.py
Multilingual text preprocessing for English, Urdu script, and Roman Urdu.

FIX H1: FEATURE_ORDER is the single source of truth for numeric feature ordering.
         Both train_model.py and predict.py import this constant — column order mismatch
         is impossible.
FIX M5: OTP keyword patterns now use word boundaries (\b) to prevent false positives
         on words like 'shopping', 'happiness', 'postcode'.
FIX M7/Urdu: Added Urdu-script urgency, OTP, and financial keyword lists so Urdu
              messages receive numeric signal alongside TF-IDF.
"""

import re
import unicodedata
from typing import Tuple, Dict, List


# ---------------------------------------------------------------------------
# H1 FIX — Single canonical feature order used by BOTH training and inference
# ---------------------------------------------------------------------------
FEATURE_ORDER: List[str] = [
    "digit_density",
    "financial_kw_count",
    "otp_pin_flag",
    "suspicious_tld_flag",
    "symbol_ratio",
    "text_length",
    "uppercase_ratio",
    "urgency_score",
    "url_count",
    "url_shortener_flag",
]
# Any code that builds the numeric vector must use:
#   [numeric_feats[k] for k in FEATURE_ORDER]
# Never use dict.values() or a local hardcoded list.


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
    r"\binaim\b": "reward",
    r"\binam\b": "reward",
    r"\bfauri\b": "urgent",
    r"\bfouri\b": "urgent",
    r"\bturant\b": "urgent",
    r"\babhi\b": "immediately",
    r"\bdarj\b": "registered",
    r"\brupay\b": "rupees",
    r"\brupee\b": "rupees",
    r"\bpkr\b": "pkr",
    r"\bhazaar\b": "thousand",
    r"\blakh\b": "lakh",
    r"\bjaldi\b": "hurry",
    r"\bwarna\b": "otherwise",
    r"\bblocked\b": "blocked",
    r"\bblock\b": "blocked",
    r"\bfreeze\b": "freeze",
    r"\bsuspend\b": "suspended",
    r"\bsuspended\b": "suspended",
    r"\bkhatra\b": "danger",
    r"\bkhatre\b": "danger",
    r"\brabta\b": "contact",
    r"\btaseeq\b": "verify",
    r"\binaam\b": "reward",
    r"\bband\b": "blocked",
    r"\bunblock\b": "unblock",
}

# ---------------------------------------------------------------------------
# Urgency / phishing keywords
# ---------------------------------------------------------------------------
URGENCY_KEYWORDS_EN: List[str] = [
    "urgent", "immediately", "now", "hurry", "expire", "expires", "expired",
    "within", "hours", "minutes", "deadline", "last chance", "final warning",
    "blocked", "suspended", "freeze", "frozen", "disconnected", "terminated",
    "action required", "verify now", "confirm now", "click here", "tap here",
    "claim now", "limited time", "do not delay", "asap", "warning",
    "account block", "band ho jayega", "hamesha ke liye",
]

URGENCY_KEYWORDS_UR_ROMAN: List[str] = [
    "fauri", "fouri", "turant", "abhi", "jaldi", "aakhri", "warna", "band",
    "rokna", "khatre", "tasdeeq", "verify", "inaim", "jeeto", "claim",
    "ghante", "minute", "expire", "suspend", "freeze", "unblock",
    "hamesha", "band ho", "taseeq", "rabta",
]

# Urdu-script urgency keywords (critical for Urdu scam detection - M7 fix)
URGENCY_KEYWORDS_URDU_SCRIPT: List[str] = [
    "فوری", "فی الفور", "ابھی", "فوراً", "بند", "معطل", "بلاک",
    "خطرہ", "آخری", "دھمکی", "وارننگ", "تصدیق", "انعام", "جیتو",
]

# ---------------------------------------------------------------------------
# M5 FIX — OTP/PIN keywords with strict word boundaries
# Multi-word sharing patterns kept separate from single-word keywords
# ---------------------------------------------------------------------------
OTP_SINGLE_KEYWORDS: List[str] = [
    r"\botp\b",
    r"\bpin\b(?!\s*code\s+required)",       # pin but not 'pin code required' in address
    r"\bpasscode\b",
    r"\bone[\s\-]time[\s\-](?:password|code)\b",
    r"\bverification[\s]+code\b",
]

OTP_SHARE_PATTERNS: List[str] = [
    r"\bshare\b.{0,20}\bcode\b",
    r"\bcode\b.{0,20}\bshare\b",
    r"\bbhejein\b.{0,15}\bcode\b",
    r"\bcode\b.{0,15}\bbhejein\b",
    r"\bsend\b.{0,15}\bcode\b",
    r"\bcode\b.{0,15}\bsend\b",
    r"\bbataen\b",                    # Roman Urdu "tell/give" OTP
    r"\bdain\b.{0,10}\bcode\b",
    r"\bcode\b.{0,10}\bdain\b",
    # Urdu script OTP patterns
    r"او ٹی پی",
    r"پن کوڈ",
    r"خفیہ کوڈ",
]

# Combined for has_otp_keyword()
_OTP_ALL_PATTERNS = [re.compile(p, re.IGNORECASE | re.DOTALL)
                     for p in OTP_SINGLE_KEYWORDS + OTP_SHARE_PATTERNS]

# Urdu-script OTP/PIN keywords
OTP_KEYWORDS_URDU_SCRIPT: List[str] = [
    "او ٹی پی", "پن", "پاسکوڈ", "خفیہ کوڈ", "تصدیقی کوڈ",
]

# Suspicious financial keywords (English + Roman Urdu)
FINANCIAL_KEYWORDS: List[str] = [
    "cnic", "account number", "iban", "bank details", "card number",
    "cvv", "expiry", "atm", "debit", "credit", "wallet", "jazzcash",
    "easypaisa", "meezan", "hbl", "ubl", "alfalah", "mcb", "sadapay",
    "nayapay", "bisp", "ehsaas", "kafaalat", "8171", "allied bank",
    "state bank", "bop", "askari",
]

# Urdu-script financial keywords (M7 fix — Urdu scam recall was 47-72%)
FINANCIAL_KEYWORDS_URDU_SCRIPT: List[str] = [
    "جیز کیش", "ایزی پیسہ", "میزان", "ایچ بی ایل", "یو بی ایل",
    "بی آئی ایس پی", "احساس", "شناختی کارڈ", "اکاؤنٹ نمبر",
    "والٹ", "پن کوڈ", "ٹرانزیکشن",
]

# URL shortener domains
URL_SHORTENERS: List[str] = [
    "bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co",
    "is.gd", "buff.ly", "adf.ly", "rb.gy", "cutt.ly",
    "shorturl.at", "tiny.cc",
]


# ---------------------------------------------------------------------------
# URL extraction  (M2 improvement — bare domains captured)
# ---------------------------------------------------------------------------

def extract_urls(text: str) -> List[str]:
    """Extract all URLs from text, including bare domains without http://."""
    result = []
    for m in re.finditer(
        r'https?://[^\s<>"{}|\\^`\[\]]+'
        r'|www\.[^\s<>"{}|\\^`\[\]]+'
        r'|(?<![/@\w])[a-zA-Z0-9\-]+\.(xyz|top|click|tk|zip|ml|ga|cf|pw|cc|'
        r'info|biz|live|site|online|shop|net|com|org|pk)(?:[/\?][^\s<>"]*)?',
        text, re.IGNORECASE
    ):
        result.append(m.group(0))
    return result


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def count_urgency_tokens(text: str) -> int:
    """Count urgency-indicating tokens in text (multilingual)."""
    text_lower = text.lower()
    count = 0
    for kw in URGENCY_KEYWORDS_EN + URGENCY_KEYWORDS_UR_ROMAN:
        if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
            count += 1
    # Urdu script urgency (no word boundaries needed — Urdu spacing differs)
    for kw in URGENCY_KEYWORDS_URDU_SCRIPT:
        if kw in text:
            count += 1
    return count


def has_otp_keyword(text: str) -> bool:
    """
    Return True if text contains OTP/PIN sharing request patterns.
    M5 FIX: Uses word-boundary anchored patterns to prevent false positives
    on words like 'shopping', 'happiness', 'postcode'.
    """
    for pat in _OTP_ALL_PATTERNS:
        if pat.search(text):
            return True
    # Urdu script OTP keywords
    for kw in OTP_KEYWORDS_URDU_SCRIPT:
        if kw in text:
            return True
    return False


def count_financial_keywords(text: str) -> int:
    """Count financial/credential-related keywords (English + Urdu)."""
    text_lower = text.lower()
    count = 0
    for kw in FINANCIAL_KEYWORDS:
        if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
            count += 1
    for kw in FINANCIAL_KEYWORDS_URDU_SCRIPT:
        if kw in text:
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
    """Normalize common Roman Urdu spelling variants to canonical equivalents."""
    result = text
    for pattern, replacement in ROMAN_UR_NORMALIZATIONS.items():
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def clean_text(text: str) -> str:
    """
    Full multilingual text cleaning pipeline for TF-IDF vectorization.

    M1 FIX: This function only does linguistic normalization — NO html.escape,
    NO SQL keyword stripping. The model was trained on raw text; serving must
    match. Sanitization (XSS/SQL) is applied only at render time in app.py.

    Steps:
      1. Type guard + truncate
      2. NFKC Unicode normalization (H4 fix — catches zero-width, fullwidth chars)
      3. Strip zero-width and control chars; preserve Urdu script U+0600-U+06FF
      4. Normalize Roman Urdu variants
      5. Lowercase ASCII; Urdu script is case-agnostic
      6. Collapse whitespace
    """
    if not isinstance(text, str):
        text = str(text)

    # Truncate to prevent quadratic regex on huge inputs (L2 fix)
    text = text[:2000]

    # NFKC normalization — catches fullwidth chars, zero-width joiners (H4)
    text = unicodedata.normalize("NFKC", text)

    # Strip zero-width characters (U+200B, U+FEFF, etc.) — injection evasion (H4)
    text = re.sub(r'[\u200B-\u200F\u202A-\u202E\uFEFF\u00AD]', '', text)

    # Remove control characters; preserve Urdu Unicode blocks
    text = re.sub(
        r'[^\x09\x0A\x0D\x20-\x7E\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]',
        ' ', text
    )

    # Normalize Roman Urdu
    text = normalize_roman_urdu(text)

    # Lowercase ASCII portion
    text = text.lower()

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def extract_numeric_features(raw_text: str) -> Dict[str, float]:
    """
    Extract the 10 numeric phishing-signal features from raw (uncleaned) text.

    Keys returned are ALWAYS in FEATURE_ORDER to guarantee column alignment.
    H1 FIX: Returns dict whose keys exactly match FEATURE_ORDER.
    """
    # Truncate (L2 fix)
    raw_text = raw_text[:2000] if raw_text else ""

    urls = extract_urls(raw_text)
    return {
        "digit_density":      digit_density(raw_text),
        "financial_kw_count": float(count_financial_keywords(raw_text)),
        "otp_pin_flag":       float(has_otp_keyword(raw_text)),
        "suspicious_tld_flag": float(has_suspicious_tld(raw_text)),
        "symbol_ratio":       symbol_ratio(raw_text),
        "text_length":        float(min(len(raw_text), 2000)),
        "uppercase_ratio":    uppercase_ratio(raw_text),
        "urgency_score":      float(count_urgency_tokens(raw_text)),
        "url_count":          float(len(urls)),
        "url_shortener_flag": float(has_url_shortener(raw_text)),
    }


def preprocess_for_tfidf(text: str) -> str:
    """Return cleaned text ready for TF-IDF vectorization."""
    return clean_text(text)


def full_preprocess(raw_text: str) -> Tuple[str, Dict[str, float]]:
    """
    Full preprocessing pipeline.

    Returns:
        (cleaned_text_for_tfidf, numeric_features_dict)
    The numeric dict keys are always in FEATURE_ORDER.
    """
    # L1 fix: guard non-string input
    if not isinstance(raw_text, str):
        raw_text = str(raw_text) if raw_text is not None else ""

    cleaned = preprocess_for_tfidf(raw_text)
    numeric_feats = extract_numeric_features(raw_text)
    return cleaned, numeric_feats
