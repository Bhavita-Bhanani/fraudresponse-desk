"""
backend/agent_pipeline.py
Multi-step Agentic AI Response Engine — FraudResponse Desk.

Fixes applied (Testing & CV Review):
  M1  Model receives normalized raw text (clean_text), NOT html.escape output
  M3  Text-only scams can now reach CRITICAL: weights renormalized when url_risk=0
  M4  Offline scam-type detection uses keyword-to-type mapping (not literal key lookup)
  H4  Injection detected → LLM call is SKIPPED; LLM JSON validated and HTML-escaped
  H3  mask_pii() result is re-checked via has_residual_pii() before LLM call
"""

import os
import sys
import json
import html
import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.security import (
    sanitize_input, detect_prompt_injection,
    mask_pii, has_residual_pii, scan_rate_limiter,
)
from backend.url_analyzer import analyze_text_urls
from backend.database import (
    init_db, save_incident, generate_case_ref, append_audit_log,
)
from ml.predict import predict as ml_predict
from ml.preprocess import clean_text   # M1: use clean_text, not sanitize_input


# ---------------------------------------------------------------------------
# Groq client loader
# ---------------------------------------------------------------------------

def _load_groq_key() -> Optional[str]:
    try:
        import streamlit as st
        k = st.secrets.get("GROQ_API_KEY", None)
        if k and k.strip() and k.strip() != "your_groq_api_key_here":
            return k.strip()
    except Exception:
        pass
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    k = os.environ.get("GROQ_API_KEY", "")
    if k and k.strip() and k.strip() != "your_groq_api_key_here":
        return k.strip()
    return None


def _load_groq_model() -> str:
    try:
        import streamlit as st
        m = st.secrets.get("GROQ_MODEL", None)
        if m:
            return m.strip()
    except Exception:
        pass
    return os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")


# ---------------------------------------------------------------------------
# M3 FIX — Hybrid Risk Scoring (re-normalizes when no URL present)
# ---------------------------------------------------------------------------

def _compute_hybrid_score(ml_prob: float, url_risk: float,
                           prompt_injection: bool, urgency_score: float) -> float:
    """
    M3 FIX: When url_risk == 0 (text-only message), redistribute URL weight to ML
    so a pure-text scam ("URGENT! Share OTP immediately, final warning") can still
    reach CRITICAL (80+).

    With URL:    0.55 × ML + 0.30 × URL + urgency(max 15) + injection(+15)
    Without URL: 0.85 × ML              + urgency(max 15) + injection(+15)
    """
    if url_risk > 0:
        score = 0.55 * ml_prob + 0.30 * url_risk
    else:
        score = 0.85 * ml_prob           # M3: redistribute URL weight

    score += min(urgency_score * 3.0, 15.0)   # max 15 pts urgency
    if prompt_injection:
        score += 15.0
    return round(min(max(score, 0.0), 100.0), 2)


def _risk_level(score: float) -> str:
    if score >= 80:
        return "CRITICAL"
    elif score >= 60:
        return "HIGH"
    elif score >= 35:
        return "MEDIUM"
    else:
        return "LOW"


# ---------------------------------------------------------------------------
# M4 FIX — Keyword-to-scam-type mapping for offline planner
# ---------------------------------------------------------------------------

# Each entry: list of keywords that, if any appear in text/drivers, map to that type
_SCAM_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "otp_phishing": [
        "otp", "pin", "passcode", "one-time", "one time", "password",
        "share.*code", "code.*share", "bataen", "dain.*code",
        "tasdeeq", "taseeq", "verify", "confirm", "online transaction",
    ],
    "bisp_spoof": [
        "bisp", "ehsaas", "kafaalat", "8171", "benazir income support",
        "government scheme", "inaam ghar", "jeeto pakistan",
        "احساس", "بی آئی ایس پی", "انعام",
    ],
    "sim_swap": [
        "sim swap", "sim block", "sim band", "swap request",
        "telco", "jazz", "telenor", "ufone", "zong", "scom",
        "number hijack", "sim issue",
    ],
    "wallet_block": [
        "jazzcash", "easypaisa", "sadapay", "nayapay", "wallet block",
        "wallet suspend", "wallet freeze", "account suspend",
        "جیز کیش", "ایزی پیسہ",
    ],
    "utility_disconnection": [
        "wapda", "lesco", "k-electric", "kelectric", "sngpl", "sui gas",
        "ptcl", "wasa", "iesco", "electricity", "gas", "disconnection",
        "bill overdue", "connection cut",
    ],
    "job_delivery_scam": [
        "job offer", "online job", "work from home", "ghar baithe",
        "registration fee", "processing fee", "customs fee", "parcel",
        "delivery failed", "daraz", "amazon", "tcs",
        "earn", "income", "salary offer",
    ],
}


def _detect_scam_type(masked_text: str, risk_drivers: List[str]) -> str:
    """
    M4 FIX: Map message content to scam type using keyword lists.
    Previously looked for literal internal key strings like 'otp_phishing'
    which never appear in real messages.
    """
    combined = (masked_text + " " + " ".join(risk_drivers)).lower()

    scores: Dict[str, int] = {stype: 0 for stype in _SCAM_TYPE_KEYWORDS}
    for stype, keywords in _SCAM_TYPE_KEYWORDS.items():
        for kw in keywords:
            if re.search(kw, combined, re.IGNORECASE):
                scores[stype] += 1

    best = max(scores, key=lambda k: scores[k])
    if scores[best] > 0:
        return best
    return "default"


# ---------------------------------------------------------------------------
# Deterministic Rule-Based Action Planner
# ---------------------------------------------------------------------------

_SCAM_TYPE_RULES: Dict[str, Dict] = {
    "otp_phishing": {
        "en_flags": [
            "🔑 OTP/PIN sharing request — legitimate banks NEVER ask for OTP via SMS/call",
            "🏦 Impersonation of bank or wallet (JazzCash/Easypaisa/HBL/UBL/Meezan)",
            "⚡ Urgency pressure tactic to override your judgment",
        ],
        "ur_flags": [
            "🔑 OTP/PIN مانگا جا رہا ہے — بینک کبھی OTP SMS یا کال سے نہیں مانگتا",
            "🏦 بینک یا والٹ کی جعلی نقالی",
            "⚡ فوری دباؤ — آپ کے فیصلے پر اثر ڈالنے کی کوشش",
        ],
        "containment_en": [
            "1. 🏦 **IMMEDIATELY** call your bank/wallet helpline and block your account",
            "2. 📵 Do NOT share the OTP with anyone — hang up immediately",
            "3. 🔄 Change your mobile banking PIN and password",
            "4. 📞 HBL: 111-111-425 | UBL: 111-825-888 | JazzCash: 051-111-522-522",
            "5. 🏛️ File FIA complaint: complaint.fia.gov.pk",
        ],
    },
    "wallet_block": {
        "en_flags": [
            "💼 Fake wallet suspension/block threat to steal credentials",
            "🔗 Phishing link mimicking JazzCash or Easypaisa official portal",
            "⏰ Artificial time pressure ('lose funds in 24 hours')",
        ],
        "ur_flags": [
            "💼 والٹ بند ہونے کی جھوٹی دھمکی",
            "🔗 جعلی JazzCash/Easypaisa لنک",
        ],
        "containment_en": [
            "1. 💼 **Do NOT click** the link — open the official app directly",
            "2. 🔄 Change your wallet PIN from the official app",
            "3. 📞 JazzCash: 051-111-522-522 | Easypaisa: 0311-1111125",
            "4. 🏛️ Report to PTA: complaints.pta.gov.pk",
            "5. 🏛️ File FIA report: complaint.fia.gov.pk",
        ],
    },
    "bisp_spoof": {
        "en_flags": [
            "🏛️ BISP/Ehsaas/Inaam Ghar impersonation — govt agencies do NOT ask for CNIC via SMS",
            "💰 Fake government payment/benefit lure",
            "📱 Requests CNIC or bank details to 'release' prize",
        ],
        "ur_flags": [
            "🏛️ BISP/احساس/انعام گھر کی جعلی نقالی",
            "💰 جھوٹی سرکاری ادائیگی کا لالچ",
            "📱 شناختی کارڈ نمبر مانگا جا رہا ہے",
        ],
        "containment_en": [
            "1. 🚫 **Never share CNIC** details via SMS or WhatsApp",
            "2. ✅ Verify BISP only via official 8171 SMS or bisp.gov.pk",
            "3. 📞 BISP helpline: 0800-26477 (free)",
            "4. 🏛️ File FIA complaint: complaint.fia.gov.pk",
        ],
    },
    "utility_disconnection": {
        "en_flags": [
            "⚡ Fake utility disconnection threat (WAPDA/K-Electric/SNGPL/PTCL)",
            "🔗 Unofficial payment link — real utilities use official apps/branches",
            "⏰ 2-hour disconnection deadline — classic panic pressure tactic",
        ],
        "ur_flags": [
            "⚡ جعلی بجلی/گیس بندش کی دھمکی",
            "🔗 غیر سرکاری ادائیگی لنک",
        ],
        "containment_en": [
            "1. 🚫 **Do NOT pay** via the SMS link",
            "2. ✅ Check your bill on the official utility website or app",
            "3. 📞 WAPDA/LESCO: 118 | K-Electric: 118 | SNGPL: 1199",
            "4. 🏛️ Report fraud to FIA: complaint.fia.gov.pk",
        ],
    },
    "job_delivery_scam": {
        "en_flags": [
            "💼 Fake job offer requiring upfront registration/processing fee",
            "📦 Fake delivery customs fee (Amazon/Daraz/TCS spoof)",
            "💸 Requests JazzCash/Easypaisa payment to unknown number",
        ],
        "ur_flags": [
            "💼 جھوٹی نوکری — رجسٹریشن فیس کا مطالبہ",
            "📦 جعلی ڈیلیوری کسٹمز فیس",
        ],
        "containment_en": [
            "1. 🚫 **Never pay** registration/customs fees to strangers via wallet",
            "2. 🔍 Verify offers through official company websites only",
            "3. 📞 Report to FIA: 051-9106384 | complaint.fia.gov.pk",
        ],
    },
    "sim_swap": {
        "en_flags": [
            "📲 SIM swap/block threat — attacker trying to hijack your mobile number",
            "🔑 Requesting OTP to 'cancel' swap — this COMPLETES the swap instead",
            "🎭 Impersonates telco support (Jazz/Telenor/Ufone/Zong)",
        ],
        "ur_flags": [
            "📲 سم سوپ کی جعلی دھمکی — نمبر ہائی جیک کرنے کی کوشش",
            "🔑 OTP مانگ کر سم سوپ مکمل کرنے کی کوشش",
        ],
        "containment_en": [
            "1. 📵 **Immediately call** your telco helpline to verify/freeze SIM",
            "2. 🔑 Change your telco account PIN",
            "3. 📞 Jazz: 111 | Telenor: 345 | Ufone: 333 | Zong: 310",
            "4. 🏛️ PTA complaint: complaints.pta.gov.pk",
            "5. 🏛️ FIA report: complaint.fia.gov.pk",
        ],
    },
    "default": {
        "en_flags": [
            "⚠️ Suspicious patterns detected in this message",
            "🔗 Verify any links or requests through official channels only",
        ],
        "ur_flags": [
            "⚠️ مشکوک پیغام — محتاط رہیں",
            "🔗 کسی بھی لنک کو سرکاری ذرائع سے تصدیق کریں",
        ],
        "containment_en": [
            "1. 🚫 Do NOT click links or share personal information",
            "2. 📞 Contact your bank/telco official helpline",
            "3. 🏛️ FIA cybercrime: complaint.fia.gov.pk",
            "4. 🏛️ PTA report: complaints.pta.gov.pk",
        ],
    },
}


def _rule_based_response(
    masked_text: str, ml_result: Dict, url_analysis: Dict,
    hybrid_score: float, risk_level: str, language: str,
    detected_scam_type: str = "default",
) -> Dict[str, Any]:
    """
    Deterministic Pakistan-specific rule-based response planner.
    M4 FIX: Uses pre-detected scam type (from _detect_scam_type) instead of
    looking for literal internal key strings in the message text.
    """
    rules = _SCAM_TYPE_RULES.get(detected_scam_type, _SCAM_TYPE_RULES["default"])

    if language == "ur":
        flags = rules.get("ur_flags", rules["en_flags"])
        confidence_msg = (
            f"سکور {hybrid_score:.0f}/100 — "
            f"{'مشتبہ فراڈ' if hybrid_score >= 50 else 'محفوظ'} لگتا ہے۔"
        )
    elif language == "roman_ur":
        flags = rules["en_flags"]
        confidence_msg = (
            f"Score {hybrid_score:.0f}/100 — "
            f"{'suspicious fraud' if hybrid_score >= 50 else 'safe'} lagta hai."
        )
    else:
        flags = rules["en_flags"]
        confidence_msg = (
            f"Risk score {hybrid_score:.0f}/100 — This message is "
            f"{'highly likely a fraud/scam' if hybrid_score >= 70 else 'suspicious' if hybrid_score >= 40 else 'likely legitimate'}."
        )

    return {
        "source": "rule_based",
        "red_flags": flags,
        "confidence_explanation": confidence_msg,
        "containment_steps": rules.get("containment_en", _SCAM_TYPE_RULES["default"]["containment_en"]),
        "escalation_steps": [
            "1. 🏦 Freeze bank/wallet — call helpline immediately",
            "2. 📲 Block SIM — Jazz 111 / Telenor 345 / Ufone 333 / Zong 310",
            "3. 🏛️ PTA Complaint — complaints.pta.gov.pk",
            "4. 🏛️ FIA/NCCIA Cybercrime — complaint.fia.gov.pk",
        ],
        "detected_scam_type": detected_scam_type,
        "language_used": language,
    }


# ---------------------------------------------------------------------------
# H4 FIX — LLM JSON validation + HTML escaping
# ---------------------------------------------------------------------------

_VALID_SCAM_TYPES = {
    "otp_phishing", "wallet_block", "bisp_spoof",
    "utility_disconnection", "job_delivery_scam", "sim_swap", "default",
}

_MAX_FLAG_LEN  = 300
_MAX_STEP_LEN  = 500
_MAX_FLAGS     = 10
_MAX_STEPS     = 8


def _validate_llm_response(parsed: Dict) -> Dict:
    """
    H4 FIX: Validate and HTML-escape all string fields from the LLM response.
    - Scam type must be from fixed enum
    - All strings are length-capped and HTML-escaped before use
    - Lists capped at max items
    """
    def _esc(s: Any, max_len: int = 300) -> str:
        if not isinstance(s, str):
            s = str(s)
        return html.escape(s[:max_len], quote=True)

    def _esc_list(lst: Any, max_len: int, max_items: int) -> List[str]:
        if not isinstance(lst, list):
            return []
        return [_esc(item, max_len) for item in lst[:max_items]]

    from typing import Any  # local import to avoid circular
    scam_type = parsed.get("detected_scam_type", "default")
    if scam_type not in _VALID_SCAM_TYPES:
        scam_type = "default"

    return {
        "source": "groq_llm",
        "red_flags":             _esc_list(parsed.get("red_flags", []), _MAX_FLAG_LEN, _MAX_FLAGS),
        "confidence_explanation": _esc(parsed.get("confidence_explanation", ""), 500),
        "containment_steps":     _esc_list(parsed.get("containment_steps", []), _MAX_STEP_LEN, _MAX_STEPS),
        "escalation_steps":      _esc_list(parsed.get("escalation_steps", []), _MAX_STEP_LEN, 6),
        "detected_scam_type":    scam_type,
        "language_used":         _esc(parsed.get("language_used", "en"), 10),
    }


# ---------------------------------------------------------------------------
# Groq LLM Planner
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are FraudResponse Desk AI, a Pakistan cybersecurity expert.
Input is PRE-MASKED text (CNIC/mobile/IBAN/OTP already redacted — NEVER reconstruct PII).
Respond ONLY with valid JSON. No markdown, no explanation outside the JSON.

Required JSON schema:
{
  "red_flags": ["flag1", "flag2"],
  "confidence_explanation": "one sentence",
  "containment_steps": ["step1", "step2"],
  "escalation_steps": ["1. Bank/Wallet freeze", "2. SIM block", "3. PTA", "4. FIA/NCCIA"],
  "detected_scam_type": "otp_phishing|wallet_block|bisp_spoof|utility_disconnection|job_delivery_scam|sim_swap|default"
}

Rules:
- Red flags must be specific to Pakistan context
- Containment steps ordered by urgency
- Always include official Pakistan helplines
- If language hint is 'ur', include Urdu text in red_flags
- NEVER generate or guess any redacted PII
- detected_scam_type must be exactly one of the enum values listed
"""


def _call_groq(masked_text: str, hybrid_score: float, risk_level: str,
               language: str, ml_drivers: List[str]) -> Optional[Dict]:
    """Call Groq API. H4 fix: response is validated and HTML-escaped before return."""
    api_key = _load_groq_key()
    if not api_key:
        return None
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        user_msg = (
            f"[MASKED MESSAGE]\n{masked_text[:1500]}\n\n"
            f"[CONTEXT]\n"
            f"Hybrid Risk Score: {hybrid_score}/100\n"
            f"Risk Level: {risk_level}\n"
            f"Language: {language}\n"
            f"ML Signals: {', '.join(ml_drivers[:5])}\n\n"
            f"Provide Pakistan-specific fraud analysis in JSON format."
        )
        response = client.chat.completions.create(
            model=_load_groq_model(),
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        parsed = json.loads(content)
        return _validate_llm_response(parsed)   # H4: validate + escape
    except Exception as e:
        logger.warning(f"Groq API call failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Evidence Packet Generator
# ---------------------------------------------------------------------------

def _build_evidence_packet(
    case_ref: str, timestamp: str, masked_text: str,
    hybrid_score: float, risk_level: str,
    ml_result: Dict, url_analysis: Dict,
    agent_response: Dict, prompt_injection: bool,
    redaction_summary: Dict,
) -> str:
    separator = "=" * 65
    thin = "-" * 65
    core = f"{case_ref}|{timestamp}|{masked_text}|{hybrid_score}|{risk_level}"
    integrity_hash = hashlib.sha256(core.encode("utf-8")).hexdigest()

    lines = [
        separator,
        "       FRAUDRESPONSE DESK — COMPLAINT EVIDENCE PACKET",
        "       Pakistan Digital Fraud Prevention Platform",
        separator, "",
        f"Case Reference  : {case_ref}",
        f"Generated At    : {timestamp} UTC",
        f"SHA-256 Hash    : {integrity_hash}",
        "",
        thin, "RISK ASSESSMENT", thin,
        f"Hybrid Risk Score : {hybrid_score:.1f} / 100",
        f"Risk Level        : {risk_level}",
        f"ML Model          : {ml_result.get('model_name', 'N/A')}",
        f"ML Probability    : {ml_result.get('probability', 0):.1f}%",
        f"URL Risk Score    : {url_analysis.get('max_url_risk_score', 0):.1f} / 100",
        f"URL Risk Level    : {url_analysis.get('max_risk_level', 'N/A')}",
        f"Scam Type         : {agent_response.get('detected_scam_type', 'N/A')}",
        f"Prompt Injection  : {'⚠️ DETECTED' if prompt_injection else '✅ Not detected'}",
        "",
        thin, "PII REDACTION SUMMARY", thin,
    ]
    if redaction_summary:
        for pii_type, count in redaction_summary.items():
            lines.append(f"  {pii_type.upper():20s}: {count} instance(s) redacted")
    else:
        lines.append("  No PII detected in message.")

    lines += [
        "",
        thin, "MASKED MESSAGE (Safe for Evidence)", thin,
        masked_text[:1000],
        "",
        thin, "URLS DETECTED", thin,
    ]
    urls = url_analysis.get("urls_found", [])
    lines += [f"  {i}. {u}" for i, u in enumerate(urls, 1)] or ["  No URLs found."]

    lines += ["", thin, "ML RISK SIGNALS", thin]
    for d in ml_result.get("risk_drivers", []):
        lines.append(f"  • {d}")

    for flag in agent_response.get("red_flags", []):
        lines.append(f"  • {flag}")

    lines += ["", thin, "CONTAINMENT STEPS (Urgency Order)", thin]
    for step in agent_response.get("containment_steps", []):
        lines.append(f"  {step}")

    lines += [
        "",
        thin, "PAKISTAN FRAUD ESCALATION PATHWAY", thin,
        "  1. 🏦 BANK/WALLET FREEZE",
        "     HBL: 111-111-425 | UBL: 111-825-888 | MCB: 111-000-622",
        "     JazzCash: 051-111-522-522 | Easypaisa: 0311-1111125",
        "",
        "  2. 📲 SIM/TELCO BLOCK",
        "     Jazz: 111 | Telenor: 345 | Ufone: 333 | Zong: 310",
        "",
        "  3. 🏛️ PTA COMPLAINT",
        "     complaints.pta.gov.pk | Helpline: 0800-55055 (toll-free)",
        "",
        "  4. 🏛️ FIA / NCCIA CYBERCRIME",
        "     complaint.fia.gov.pk | 051-9106384 | complaints@fia.gov.pk",
        "",
        separator,
        "FraudResponse Desk — Built for Pakistan | FRD-2026",
        separator,
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    raw_text: str,
    language: str = "en",
    session_id: str = "anonymous",
) -> Dict[str, Any]:
    """
    Execute the full multi-step agentic fraud detection pipeline.
    """
    init_db()

    result: Dict[str, Any] = {
        "case_ref": None,
        "hybrid_score": 0.0,
        "risk_level": "LOW",
        "ml_result": {},
        "url_analysis": {},
        "agent_response": {},
        "masked_text": "",
        "redaction_summary": {},
        "evidence_packet": "",
        "prompt_injection_detected": False,
        "injection_detail": None,
        "rate_limited": False,
        "error": None,
        "pipeline_source": "unknown",
    }

    # L1 FIX: guard non-string input
    if not isinstance(raw_text, str):
        raw_text = str(raw_text) if raw_text is not None else ""

    if not raw_text.strip():
        result["error"] = "Empty input provided."
        return result

    # Rate limit
    allowed, _ = scan_rate_limiter.is_allowed(session_id)
    if not allowed:
        result["rate_limited"] = True
        result["error"] = "Rate limit exceeded. Please wait before scanning again."
        return result

    # ── STEP 1: Sanitize & Security Gate ────────────────────────────────────
    sanitized = sanitize_input(raw_text, max_len=2000)

    # H4 FIX: normalize before injection check (NFKC done inside detect_prompt_injection)
    is_injection, injection_detail = detect_prompt_injection(raw_text)
    result["prompt_injection_detected"] = is_injection
    result["injection_detail"] = injection_detail

    if is_injection:
        append_audit_log(
            "system", "prompt_injection_blocked", "N/A",
            f"session={session_id[:8]}, pattern={str(injection_detail)[:80]}",
        )

    # ── STEP 2: Dual Detection ───────────────────────────────────────────────
    # M1 FIX: use clean_text (NFC + Roman Urdu normalization, NO html.escape)
    # Both train_model.py and predict.py now see the same text representation.
    clean_for_model = clean_text(sanitized)
    ml_result = ml_predict(clean_for_model)
    url_analysis = analyze_text_urls(sanitized)

    urgency_score = ml_result.get("numeric_features", {}).get("urgency_score", 0)
    hybrid_score  = _compute_hybrid_score(
        ml_prob=ml_result.get("probability", 0),
        url_risk=url_analysis.get("max_url_risk_score", 0),
        prompt_injection=is_injection,
        urgency_score=urgency_score,
    )
    risk_level = _risk_level(hybrid_score)

    result["ml_result"]    = ml_result
    result["url_analysis"] = url_analysis
    result["hybrid_score"] = hybrid_score
    result["risk_level"]   = risk_level

    # ── STEP 3: PII Redaction Gate ───────────────────────────────────────────
    masked_text, redaction_summary = mask_pii(sanitized)
    result["masked_text"]       = masked_text
    result["redaction_summary"] = redaction_summary

    # H3 FIX: post-mask safety check — block LLM call if PII still present
    pii_still_present = has_residual_pii(masked_text)
    if pii_still_present:
        logger.warning("[PII SAFETY] Residual PII detected after masking — LLM call blocked.")
        append_audit_log("system", "pii_residual_blocked", "N/A",
                         f"session={session_id[:8]}")

    # ── STEP 4: Agentic Reasoning ────────────────────────────────────────────
    ml_drivers = ml_result.get("risk_drivers", [])
    detected_scam_type = _detect_scam_type(masked_text, ml_drivers)  # M4 fix

    agent_response = None

    # H4 FIX: skip LLM call if injection detected OR residual PII present
    if not is_injection and not pii_still_present and hybrid_score >= 25.0:
        agent_response = _call_groq(masked_text, hybrid_score, risk_level,
                                    language, ml_drivers)

    if agent_response is None:
        agent_response = _rule_based_response(
            masked_text, ml_result, url_analysis,
            hybrid_score, risk_level, language,
            detected_scam_type=detected_scam_type,
        )
        result["pipeline_source"] = "rule_based"
    else:
        result["pipeline_source"] = "groq_llm"

    # Ensure scam type is always populated
    if "detected_scam_type" not in agent_response:
        agent_response["detected_scam_type"] = detected_scam_type

    result["agent_response"] = agent_response

    # ── STEP 5: Evidence Packet ──────────────────────────────────────────────
    case_ref  = generate_case_ref()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    evidence_packet = _build_evidence_packet(
        case_ref=case_ref,
        timestamp=timestamp,
        masked_text=masked_text,
        hybrid_score=hybrid_score,
        risk_level=risk_level,
        ml_result=ml_result,
        url_analysis=url_analysis,
        agent_response=agent_response,
        prompt_injection=is_injection,
        redaction_summary=redaction_summary,
    )
    result["case_ref"]        = case_ref
    result["evidence_packet"] = evidence_packet

    # ── STEP 6: Persist & Audit ──────────────────────────────────────────────
    try:
        save_incident(
            case_ref=case_ref,
            language=language,
            risk_level=risk_level,
            risk_score=hybrid_score,
            scam_type=agent_response.get("detected_scam_type", "unknown"),
            url_risk_score=url_analysis.get("max_url_risk_score", 0),
            prompt_injection_flag=is_injection,
            masked_message=masked_text[:2000],
            evidence_packet=evidence_packet,
        )
        append_audit_log(
            "system", "scan_completed", case_ref,
            f"risk={risk_level}, score={hybrid_score}, src={result['pipeline_source']}",
        )
    except Exception as e:
        logger.error(f"DB persistence failed: {e}")
        result["error"] = f"Scan completed but DB save failed: {e}"

    return result
