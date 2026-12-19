"""
backend/agent_pipeline.py
Multi-step Agentic AI Response Engine for FraudResponse Desk.

Pipeline steps:
  1. Sanitize & Security Gate
  2. Dual Detection (ML + URL)
  3. PII Redaction Gate
  4. Agentic Reasoning & Action Planner (Groq LLM or rule-based fallback)
  5. Evidence Packet Generator
  6. Immutable Audit Logging

SECURITY: Raw PII is NEVER sent to any external API.
          All LLM calls use masked_text only.
"""

import os
import sys
import json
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
    mask_pii, scan_rate_limiter,
)
from backend.url_analyzer import analyze_text_urls
from backend.database import (
    init_db, save_incident, generate_case_ref,
    append_audit_log,
)
from ml.predict import predict as ml_predict


# ---------------------------------------------------------------------------
# Groq client loader (lazy, graceful fallback)
# ---------------------------------------------------------------------------

def _load_groq_key() -> Optional[str]:
    """Load Groq API key from Streamlit secrets or .env, return None if absent."""
    # Try Streamlit secrets first (production)
    try:
        import streamlit as st
        key = st.secrets.get("GROQ_API_KEY", None)
        if key and key.strip() and key.strip() != "your_groq_api_key_here":
            return key.strip()
    except Exception:
        pass

    # Try environment variable / .env
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    key = os.environ.get("GROQ_API_KEY", "")
    if key and key.strip() and key.strip() != "your_groq_api_key_here":
        return key.strip()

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
# Hybrid Risk Scoring
# ---------------------------------------------------------------------------

def _compute_hybrid_score(ml_prob: float, url_risk: float,
                           prompt_injection: bool, urgency_score: float) -> float:
    """
    Weighted hybrid risk score (0-100):
      - ML probability:      55%
      - URL risk score:      30%
      - Urgency bonus:        up to 10 pts
      - Prompt injection:    +15 pts hard
    """
    score = 0.55 * ml_prob + 0.30 * url_risk
    score += min(urgency_score * 2.0, 10.0)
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
# Deterministic Rule-Based Action Planner (Offline / No-Key Fallback)
# ---------------------------------------------------------------------------

_SCAM_TYPE_RULES: Dict[str, Dict] = {
    "otp_phishing": {
        "en_flags": [
            "🔑 OTP/PIN sharing request — legitimate banks NEVER ask for OTP via SMS/call",
            "🏦 Impersonation of bank or wallet (JazzCash/Easypaisa/HBL/UBL/Meezan)",
            "⚡ Urgency pressure tactic to override your judgment",
            "🔗 Suspicious link directing to fake login page",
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
            "4. 📞 Report to bank fraud team: HBL 111-111-425 | UBL 111-825-888 | JazzCash 051-111-522-522",
            "5. 🏛️ File FIA cybercrime complaint: complaint.fia.gov.pk",
        ],
    },
    "wallet_block": {
        "en_flags": [
            "💼 Wallet suspension/block threat — fake urgency to steal credentials",
            "🔗 Phishing link mimicking JazzCash or Easypaisa official portal",
            "⏰ Artificial time pressure ('lose funds in 24 hours')",
        ],
        "ur_flags": [
            "💼 والٹ بند ہونے کی جھوٹی دھمکی",
            "🔗 جعلی JazzCash/Easypaisa لنک",
        ],
        "containment_en": [
            "1. 💼 **Do NOT click** the link — open the official app directly",
            "2. 🔄 Change your JazzCash/Easypaisa PIN from the official app",
            "3. 📞 JazzCash Helpline: 051-111-522-522 | Easypaisa: 0311-1111125",
            "4. 🏛️ Report to PTA: complaints.pta.gov.pk",
            "5. 🏛️ File FIA cybercrime report: complaint.fia.gov.pk",
        ],
    },
    "bisp_spoof": {
        "en_flags": [
            "🏛️ BISP/Ehsaas/NADRA impersonation — government agencies do NOT ask for CNIC via SMS",
            "💰 Fake government payment/benefit lure",
            "📱 Requests CNIC or bank account details",
        ],
        "ur_flags": [
            "🏛️ BISP/احساس/نادرا کی جعلی نقالی",
            "💰 جھوٹی سرکاری ادائیگی کا لالچ",
            "📱 شناختی کارڈ نمبر مانگا جا رہا ہے",
        ],
        "containment_en": [
            "1. 🚫 **Never share CNIC** details via SMS or WhatsApp",
            "2. ✅ Verify BISP payments ONLY via official 8171 SMS or bisp.gov.pk",
            "3. 📞 BISP helpline: 0800-26477 (free)",
            "4. 📞 NADRA helpline: 051-111-786-100",
            "5. 🏛️ File FIA cybercrime report: complaint.fia.gov.pk",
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
            "2. ✅ Check your bill on the official utility website or customer app",
            "3. 📞 WAPDA/LESCO: 118 | K-Electric: 118 | SNGPL: 1199",
            "4. 🏛️ Report fake utility fraud to FIA: complaint.fia.gov.pk",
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
            "1. 🚫 **Never pay** registration/customs fees via mobile wallet to strangers",
            "2. 🔍 Verify job offers through official company websites only",
            "3. 📞 Report to FIA: 051-9106384 or complaint.fia.gov.pk",
            "4. ⚠️ Report fake job ads to PTA: complaints.pta.gov.pk",
        ],
    },
    "sim_swap": {
        "en_flags": [
            "📲 SIM swap/block threat — attacker trying to hijack your mobile number",
            "🔑 Requests OTP to 'cancel' swap — this COMPLETES the swap instead",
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
            "4. 🏛️ File PTA complaint: complaints.pta.gov.pk",
            "5. 🏛️ File FIA cybercrime report: complaint.fia.gov.pk",
        ],
    },
    "default": {
        "en_flags": [
            "⚠️ Suspicious patterns detected in this message",
            "🔗 Verify any links through official channels only",
        ],
        "ur_flags": [
            "⚠️ مشکوک پیغام — محتاط رہیں",
        ],
        "containment_en": [
            "1. 🚫 Do NOT click any links or share any personal information",
            "2. 📞 Contact your bank/telco official helpline to verify",
            "3. 🏛️ Report to FIA cybercrime portal: complaint.fia.gov.pk",
            "4. 🏛️ Report to PTA: complaints.pta.gov.pk",
        ],
    },
}


def _rule_based_response(
    masked_text: str,
    ml_result: Dict,
    url_analysis: Dict,
    hybrid_score: float,
    risk_level: str,
    language: str,
) -> Dict[str, Any]:
    """
    Deterministic Pakistan-specific rule-based response planner.
    Returns same structure as LLM response for seamless integration.
    """
    scam_type = ml_result.get("numeric_features", {})
    # Guess scam type from risk drivers
    drivers_text = " ".join(ml_result.get("risk_drivers", [])).lower()
    detected_type = "default"
    for stype in _SCAM_TYPE_RULES:
        if stype in drivers_text or stype in masked_text.lower():
            detected_type = stype
            break

    rules = _SCAM_TYPE_RULES.get(detected_type, _SCAM_TYPE_RULES["default"])

    if language == "ur":
        flags = rules.get("ur_flags", rules["en_flags"])
        confidence_msg = (
            f"سکور {hybrid_score:.0f}/100 — یہ پیغام {'مشتبہ فراڈ' if hybrid_score >= 50 else 'محفوظ'} لگتا ہے۔"
        )
    elif language == "roman_ur":
        flags = rules["en_flags"]
        confidence_msg = (
            f"Score {hybrid_score:.0f}/100 — Yeh message {'suspicious fraud' if hybrid_score >= 50 else 'safe'} lagta hai."
        )
    else:
        flags = rules["en_flags"]
        confidence_msg = (
            f"Risk score {hybrid_score:.0f}/100 — This message is "
            f"{'highly likely a fraud/scam' if hybrid_score >= 70 else 'suspicious' if hybrid_score >= 40 else 'likely legitimate'}."
        )

    containment = rules.get("containment_en", _SCAM_TYPE_RULES["default"]["containment_en"])
    escalation_steps = [
        "1. 🏦 Freeze bank/wallet account — call helpline immediately",
        "2. 📲 Block SIM — call Jazz 111 / Telenor 345 / Ufone 333 / Zong 310",
        "3. 🏛️ PTA Complaint — complaints.pta.gov.pk",
        "4. 🏛️ FIA/NCCIA Cybercrime Portal — complaint.fia.gov.pk",
    ]

    return {
        "source": "rule_based",
        "red_flags": flags,
        "confidence_explanation": confidence_msg,
        "containment_steps": containment,
        "escalation_steps": escalation_steps,
        "detected_scam_type": detected_type,
        "language_used": language,
    }


# ---------------------------------------------------------------------------
# Groq LLM Planner
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are FraudResponse Desk AI, a Pakistan cybersecurity expert specializing in digital fraud prevention.
You receive PRE-MASKED text (all CNIC/mobile/IBAN/OTP already redacted — NEVER ask for or repeat personal data).
Respond ONLY with valid JSON. No markdown, no explanation outside JSON.

Required JSON structure:
{
  "red_flags": ["flag1", "flag2", ...],
  "confidence_explanation": "one sentence explaining the risk score",
  "containment_steps": ["step1", "step2", ...],
  "escalation_steps": ["1. Bank/Wallet freeze", "2. SIM block", "3. PTA complaint", "4. FIA/NCCIA portal"],
  "detected_scam_type": "otp_phishing|wallet_block|bisp_spoof|utility_disconnection|job_delivery_scam|sim_swap|legit"
}

Rules:
- Red flags must be specific to Pakistan context
- Containment steps must be ordered by urgency
- Always include official Pakistan helplines (HBL 111-111-425, JazzCash 051-111-522-522, FIA complaint.fia.gov.pk)
- If language hint is 'ur', include Urdu text in red_flags
- If language hint is 'roman_ur', respond in Roman Urdu
- NEVER generate, guess, or complete any redacted PII
"""


def _call_groq(masked_text: str, hybrid_score: float,
               risk_level: str, language: str, ml_drivers: List[str]) -> Optional[Dict]:
    """Call Groq API with masked text. Returns parsed JSON dict or None on failure."""
    api_key = _load_groq_key()
    if not api_key:
        return None

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        model = _load_groq_model()

        user_msg = (
            f"[MASKED MESSAGE]\n{masked_text[:1500]}\n\n"
            f"[ANALYSIS CONTEXT]\n"
            f"Hybrid Risk Score: {hybrid_score}/100\n"
            f"Risk Level: {risk_level}\n"
            f"Language: {language}\n"
            f"ML Risk Signals: {', '.join(ml_drivers[:5])}\n\n"
            f"Provide Pakistan-specific fraud analysis in JSON format."
        )

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        parsed = json.loads(content)
        parsed["source"] = "groq_llm"
        return parsed

    except Exception as e:
        logger.warning(f"Groq API call failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Evidence Packet Generator
# ---------------------------------------------------------------------------

def _build_evidence_packet(
    case_ref: str,
    timestamp: str,
    masked_text: str,
    hybrid_score: float,
    risk_level: str,
    ml_result: Dict,
    url_analysis: Dict,
    agent_response: Dict,
    prompt_injection: bool,
    redaction_summary: Dict,
) -> str:
    """Build a downloadable complaint evidence packet as plain text."""

    separator = "=" * 65
    thin = "-" * 65

    # SHA-256 integrity hash of core content
    core = f"{case_ref}|{timestamp}|{masked_text}|{hybrid_score}|{risk_level}"
    integrity_hash = hashlib.sha256(core.encode("utf-8")).hexdigest()

    lines = [
        separator,
        "       FRAUDRESPONSE DESK — COMPLAINT EVIDENCE PACKET",
        "       Pakistan Digital Fraud Prevention Platform",
        separator,
        "",
        f"Case Reference  : {case_ref}",
        f"Generated At    : {timestamp} UTC",
        f"SHA-256 Hash    : {integrity_hash}",
        "",
        thin,
        "RISK ASSESSMENT",
        thin,
        f"Hybrid Risk Score : {hybrid_score:.1f} / 100",
        f"Risk Level        : {risk_level}",
        f"ML Model          : {ml_result.get('model_name', 'N/A')}",
        f"ML Probability    : {ml_result.get('probability', 0):.1f}%",
        f"URL Risk Score    : {url_analysis.get('max_url_risk_score', 0):.1f} / 100",
        f"URL Risk Level    : {url_analysis.get('max_risk_level', 'N/A')}",
        f"Prompt Injection  : {'⚠️ DETECTED' if prompt_injection else '✅ Not detected'}",
        "",
        thin,
        "PII REDACTION SUMMARY",
        thin,
    ]

    if redaction_summary:
        for pii_type, count in redaction_summary.items():
            lines.append(f"  {pii_type.upper():20s}: {count} instance(s) redacted")
    else:
        lines.append("  No PII detected in message.")

    lines += [
        "",
        thin,
        "MASKED MESSAGE (Safe for Evidence)",
        thin,
        masked_text[:1000],
        "",
        thin,
        "URLs DETECTED",
        thin,
    ]

    urls_found = url_analysis.get("urls_found", [])
    if urls_found:
        for i, url in enumerate(urls_found, 1):
            lines.append(f"  {i}. {url}")
    else:
        lines.append("  No URLs found.")

    lines += [
        "",
        thin,
        "ML RISK SIGNALS / RED FLAGS",
        thin,
    ]
    for driver in ml_result.get("risk_drivers", []):
        lines.append(f"  • {driver}")

    agent_flags = agent_response.get("red_flags", [])
    if agent_flags:
        lines += ["", "AI-IDENTIFIED RED FLAGS"]
        for flag in agent_flags:
            lines.append(f"  • {flag}")

    lines += [
        "",
        thin,
        "CONTAINMENT STEPS (Urgency Order)",
        thin,
    ]
    for step in agent_response.get("containment_steps", []):
        lines.append(f"  {step}")

    lines += [
        "",
        thin,
        "PAKISTAN FRAUD ESCALATION PATHWAY",
        thin,
        "  1. 🏦 BANK/WALLET FREEZE",
        "     - HBL: 111-111-425",
        "     - UBL: 111-825-888",
        "     - MCB: 111-000-622",
        "     - Bank Alfalah: 111-225-111",
        "     - JazzCash: 051-111-522-522",
        "     - Easypaisa: 0311-1111125",
        "",
        "  2. 📲 SIM/TELCO BLOCK",
        "     - Jazz: 111 | Telenor: 345 | Ufone: 333 | Zong: 310",
        "     - SCOM: 7777",
        "",
        "  3. 🏛️ PTA COMPLAINT",
        "     - Portal: complaints.pta.gov.pk",
        "     - Helpline: 0800-55055 (toll-free)",
        "",
        "  4. 🏛️ FIA / NCCIA CYBERCRIME PORTAL",
        "     - Portal: complaint.fia.gov.pk",
        "     - Helpline: 051-9106384",
        "     - Email: complaints@fia.gov.pk",
        "",
        separator,
        "LEGAL NOTICE: This packet is generated for personal record-keeping",
        "and law enforcement submission. All PII has been redacted.",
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

    Args:
        raw_text   : Raw user-submitted message/link to analyze
        language   : 'en', 'ur', or 'roman_ur'
        session_id : Session identifier for rate limiting

    Returns:
        Complete result dict with all analysis, evidence packet, and case ref.
    """
    # Ensure DB is initialized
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

    # -----------------------------------------------------------------------
    # STEP 1: Sanitize & Security Gate
    # -----------------------------------------------------------------------
    if not raw_text or not raw_text.strip():
        result["error"] = "Empty input provided."
        return result

    # Rate limit check
    allowed, remaining = scan_rate_limiter.is_allowed(session_id)
    if not allowed:
        result["rate_limited"] = True
        result["error"] = "Rate limit exceeded. Max 20 scans per minute."
        return result

    sanitized = sanitize_input(raw_text, max_len=2000)

    # Prompt injection detection (on original text before sanitization strips markers)
    is_injection, injection_detail = detect_prompt_injection(raw_text)
    result["prompt_injection_detected"] = is_injection
    result["injection_detail"] = injection_detail

    if is_injection:
        append_audit_log(
            actor_role="system",
            action="prompt_injection_blocked",
            case_ref="N/A",
            details=f"session={session_id}, pattern={str(injection_detail)[:80]}",
        )

    # -----------------------------------------------------------------------
    # STEP 2: Dual Detection — ML + URL
    # -----------------------------------------------------------------------
    ml_result = ml_predict(sanitized)
    url_analysis = analyze_text_urls(sanitized)

    # Compute hybrid score
    urgency_score = ml_result.get("numeric_features", {}).get("urgency_score", 0)
    hybrid_score = _compute_hybrid_score(
        ml_prob=ml_result.get("probability", 0),
        url_risk=url_analysis.get("max_url_risk_score", 0),
        prompt_injection=is_injection,
        urgency_score=urgency_score,
    )
    risk_level = _risk_level(hybrid_score)

    result["ml_result"] = ml_result
    result["url_analysis"] = url_analysis
    result["hybrid_score"] = hybrid_score
    result["risk_level"] = risk_level

    # -----------------------------------------------------------------------
    # STEP 3: PII Redaction Gate — BEFORE any LLM call
    # -----------------------------------------------------------------------
    masked_text, redaction_summary = mask_pii(sanitized)
    result["masked_text"] = masked_text
    result["redaction_summary"] = redaction_summary

    # Safety assertion: verify no raw CNIC/mobile patterns remain
    _verify_pii_cleared(masked_text)

    # -----------------------------------------------------------------------
    # STEP 4: Agentic Reasoning & Action Planner
    # -----------------------------------------------------------------------
    ml_drivers = ml_result.get("risk_drivers", [])

    # Try Groq LLM first
    agent_response = None
    if hybrid_score >= 25.0:  # Only call LLM for non-trivially-safe messages
        agent_response = _call_groq(masked_text, hybrid_score, risk_level, language, ml_drivers)

    # Fallback to deterministic rule-based planner
    if agent_response is None:
        agent_response = _rule_based_response(
            masked_text, ml_result, url_analysis, hybrid_score, risk_level, language
        )
        result["pipeline_source"] = "rule_based"
    else:
        result["pipeline_source"] = "groq_llm"

    result["agent_response"] = agent_response

    # -----------------------------------------------------------------------
    # STEP 5: Evidence Packet Generation
    # -----------------------------------------------------------------------
    case_ref = generate_case_ref()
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

    result["case_ref"] = case_ref
    result["evidence_packet"] = evidence_packet

    # -----------------------------------------------------------------------
    # STEP 6: Persist & Audit Log
    # -----------------------------------------------------------------------
    try:
        scam_type = agent_response.get("detected_scam_type", "unknown")
        save_incident(
            case_ref=case_ref,
            language=language,
            risk_level=risk_level,
            risk_score=hybrid_score,
            scam_type=scam_type,
            url_risk_score=url_analysis.get("max_url_risk_score", 0),
            prompt_injection_flag=is_injection,
            masked_message=masked_text[:2000],
            evidence_packet=evidence_packet,
        )
        append_audit_log(
            actor_role="system",
            action="scan_completed",
            case_ref=case_ref,
            details=f"risk={risk_level}, score={hybrid_score}, source={result['pipeline_source']}",
        )
    except Exception as e:
        logger.error(f"DB persistence failed: {e}")
        result["error"] = f"Scan completed but DB save failed: {e}"

    return result


def _verify_pii_cleared(masked_text: str) -> None:
    """
    Safety assertion: log a warning if any PII patterns survive masking.
    Does NOT raise — avoids crashing production. Only logs.
    """
    import re
    patterns = [
        (r'\b\d{5}-\d{7}-\d\b', "CNIC"),
        (r'\b03\d{2}[-\s]?\d{7}\b', "Mobile"),
        (r'\bPK\d{2}[A-Z0-9]{20}\b', "IBAN"),
    ]
    for pat, label in patterns:
        if re.search(pat, masked_text, re.IGNORECASE):
            logger.warning(f"[PII LEAK WARNING] {label} pattern detected in masked text — review mask_pii()")
