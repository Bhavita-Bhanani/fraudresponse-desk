"""
app.py  —  FraudResponse Desk
Multilingual (English | اردو | Roman Urdu) digital fraud prevention platform for Pakistan.

Run:  streamlit run app.py
"""

import io
import os
import sys
import html
import json
import time
import uuid
import textwrap
from pathlib import Path
from datetime import datetime, timezone

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Optional libraries for Screenshot OCR & Multi-format Report Downloads
try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

try:
    from docx import Document
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

# Backend imports
from backend.agent_pipeline import run_pipeline
from backend.database import (
    init_db, get_incident_by_ref, get_all_incidents,
    update_incident_status, get_kpi_metrics,
    authenticate_user, get_audit_logs, verify_audit_chain,
    append_audit_log, send_admin_alert,
)
from backend.security import sanitize_input

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudResponse Desk | Pakistan",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT (needed early for RTL CSS)
# ─────────────────────────────────────────────────────────────────────────────
def _init_session():
    defaults = {
        "language": "en",
        "scan_result": None,
        "panic_checks": {},
        "admin_authenticated": False,
        "admin_user": None,
        "session_id": str(uuid.uuid4())[:12],
        "ocr_text": "",
        "scanner_input": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session()
init_db()

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS + MOBILE RESPONSIVENESS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] { font-family: 'Segoe UI', Tahoma, sans-serif; }

/* ── Hero header ── */
.hero-header {
    background: linear-gradient(135deg, #1A1A2E 0%, #C0392B 100%);
    border-radius: 14px;
    padding: 28px 36px;
    margin-bottom: 20px;
    color: white;
}
.hero-header h1 { font-size: 2.1rem; margin: 0 0 4px 0; font-weight: 800; }
.hero-header p  { font-size: 1.0rem; margin: 0; opacity: 0.88; }

/* ── Risk badges ── */
.badge-critical { background:#C0392B; color:#fff; padding:5px 14px; border-radius:20px; font-weight:700; font-size:0.95rem; display:inline-block; }
.badge-high     { background:#E67E22; color:#fff; padding:5px 14px; border-radius:20px; font-weight:700; font-size:0.95rem; display:inline-block; }
.badge-medium   { background:#F1C40F; color:#1A1A2E; padding:5px 14px; border-radius:20px; font-weight:700; font-size:0.95rem; display:inline-block; }
.badge-low      { background:#27AE60; color:#fff; padding:5px 14px; border-radius:20px; font-weight:700; font-size:0.95rem; display:inline-block; }
.badge-safe     { background:#2ECC71; color:#fff; padding:5px 14px; border-radius:20px; font-weight:700; font-size:0.95rem; display:inline-block; }

/* ── Info cards ── */
.info-card {
    background: #F4F6F8;
    border-left: 4px solid #C0392B;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
}
.warn-card {
    background: #FFF3CD;
    border-left: 4px solid #F39C12;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
}
.success-card {
    background: #D5F5E3;
    border-left: 4px solid #27AE60;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
}
.danger-card {
    background: #FADBD8;
    border-left: 4px solid #C0392B;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
}

/* ── KPI cards ── */
.kpi-card {
    background: white;
    border: 1px solid #E0E0E0;
    border-radius: 10px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 2px 6px rgba(0,0,0,0.07);
    margin-bottom: 10px;
}
.kpi-number { font-size: 2.4rem; font-weight: 800; color: #C0392B; }
.kpi-label  { font-size: 0.85rem; color: #555; margin-top: 2px; }

/* ── Checklist items ── */
.check-done { color: #27AE60; font-weight: 600; }
.check-todo { color: #888; }

/* ── Urdu RTL utility ── */
.urdu-text { direction: rtl; text-align: right; font-size: 1.05rem; line-height: 1.85; }

/* ── Tab styling ── */
div[data-testid="stTabs"] button {
    font-size: 0.95rem;
    font-weight: 600;
    padding: 8px 18px;
}

/* ── Evidence packet ── */
.evidence-box {
    background: #0D1117;
    color: #58D68D;
    font-family: 'Courier New', monospace;
    font-size: 0.78rem;
    padding: 16px;
    border-radius: 8px;
    max-height: 320px;
    overflow-y: auto;
    white-space: pre-wrap;
    direction: ltr;
    text-align: left;
}

/* ── Responsive on mobile / small screens ── */
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        padding-top: 1.2rem !important;
    }
    .hero-header {
        padding: 18px 16px;
        border-radius: 10px;
    }
    .hero-header h1 { font-size: 1.4rem; line-height: 1.25; }
    .hero-header p  { font-size: 0.88rem; }
    .kpi-card { padding: 12px 10px; }
    .kpi-number { font-size: 1.7rem; }
    .info-card, .warn-card, .success-card, .danger-card {
        padding: 12px 14px;
        font-size: 0.92rem;
    }
    .badge-critical, .badge-high, .badge-medium, .badge-low, .badge-safe {
        font-size: 0.82rem;
        padding: 4px 10px;
        margin-top: 4px;
    }
    div[data-testid="stTabs"] [role="tablist"] {
        overflow-x: auto;
        flex-wrap: nowrap;
        gap: 4px;
    }
    div[data-testid="stTabs"] button {
        font-size: 0.82rem;
        padding: 6px 10px;
        white-space: nowrap;
    }
    .stButton > button, .stDownloadButton > button {
        width: 100%;
        min-height: 44px;
        font-size: 0.9rem;
    }
    .evidence-box {
        font-size: 0.72rem;
        padding: 10px;
    }
}
</style>
""", unsafe_allow_html=True)

# Apply full RTL alignment across the page whenever Urdu is selected
if st.session_state.language == "ur":
    st.markdown("""
    <style>
    .hero-header,
    .info-card,
    .warn-card,
    .success-card,
    .danger-card,
    div[data-testid="stMarkdownContainer"],
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpanderDetails"],
    div[data-testid="stForm"],
    div[data-testid="stCheckbox"] label,
    div[data-testid="stAlert"],
    textarea,
    input[type="text"],
    div[data-testid="stTabs"] [role="tablist"] {
        direction: rtl !important;
        text-align: right !important;
    }
    .info-card, .warn-card, .success-card, .danger-card {
        border-left: none !important;
        border-right: 4px solid #C0392B !important;
    }
    .warn-card    { border-right-color: #F39C12 !important; }
    .success-card { border-right-color: #27AE60 !important; }
    .danger-card  { border-right-color: #C0392B !important; }
    /* Keep reference IDs, code blocks, and evidence box readable LTR */
    code, pre, .evidence-box, .kpi-card {
        direction: ltr !important;
        text-align: left !important;
    }
    .kpi-card { text-align: center !important; }
    </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOCALIZATION STRINGS
# ─────────────────────────────────────────────────────────────────────────────
I18N = {
    "en": {
        "title":                "🛡️ FraudResponse Desk",
        "subtitle":             "Pakistan's Digital Fraud Prevention, Detection & Evidence Platform",
        "tab_scanner":          "🔍 Fraud Scanner",
        "tab_panic":            "🚨 1-Click Panic Mode",
        "tab_tracker":          "📋 Case Tracker",
        "tab_admin":            "🔐 Admin Portal",
        "scan_title":           "Paste Suspicious Message / Link or Upload Screenshot",
        "scan_btn":             "🔍 Analyze for Fraud",
        "sample_title":         "Try a Sample Scam",
        "sample_note":          "⚠️ These are realistic scam examples for testing only.",
        "scam_samples_lbl":     "**Scam Samples:**",
        "legit_samples_lbl":    "**Legitimate Samples (should score LOW/SAFE):**",
        "ocr_title":            "📸 Scan Screenshot / Image (OCR)",
        "ocr_caption":          "Upload or drag-and-drop a screenshot of an SMS, WhatsApp message, or email to extract text and check if it is a scam.",
        "ocr_extract_btn":      "🔎 Extract Text & Load into Scanner",
        "ocr_spinner":          "Reading text from screenshot…",
        "ocr_uploaded_cap":     "Uploaded Screenshot",
        "ocr_empty_warn":       "No readable text found in this image. Try a clearer, brighter screenshot.",
        "ocr_success":          "Text extracted! Review it below and click **Analyze for Fraud**.",
        "placeholder":          "Paste suspicious SMS, WhatsApp message, email, or link here…",
        "chars_label":          "characters",
        "empty_input_warn":     "Please paste a message or scan a screenshot first.",
        "scanning_spinner":     "🔍 Running 6-step fraud detection pipeline…",
        "rate_limit_err":       "⏱️ Rate limit reached. Please wait 60 seconds before scanning again.",
        "injection_warn":       "⚠️ Prompt Injection Attempt Blocked",
        "injection_desc":       "This message contains instructions attempting to hijack the AI system. The injection was blocked and the scan continued safely.",
        "case_ref_lbl":         "Case Reference:",
        "pipeline_lbl":         "Pipeline:",
        "pipeline_llm":         "Groq LLM",
        "pipeline_rule":        "Rule-Based Fallback",
        "fraud_detected":       "🚨 FRAUD / SCAM DETECTED",
        "confidence_lbl":       "Confidence:",
        "scam_type_lbl":        "Detected scam type:",
        "safe_msg":             "✅ This message appears SAFE. No significant fraud signals detected.",
        "score_lbl":            "Score:",
        "breakdown_hdr":        "#### 📊 Risk Score Breakdown",
        "risk_score":           "Hybrid Risk Score",
        "ml_score":             "ML Probability",
        "url_score":            "URL Risk Score",
        "red_flags":            "🚩 Red Flags Detected",
        "url_analysis_lbl":     "**🔗 URL Analysis:**",
        "containment":          "🛡️ Containment Steps",
        "escalation_lbl":       "**🏛️ Escalation Pathway:**",
        "pii_summary":          "🔒 PII Redaction Summary",
        "pii_redacted_txt":     "instance(s) redacted before AI processing",
        "pii_preview_cap":      "🔒 Masked message sent to AI (safe preview):",
        "no_pii_msg":           "🔒 No PII detected in message.",
        "ai_analysis_lbl":      "AI Analysis:",
        "download_hdr":         "#### 📄 Download Complaint Evidence Packet",
        "preview_btn":          "👁️ Preview Evidence Packet",
        "dl_txt":               "📄 TXT",
        "dl_pdf":               "📕 PDF",
        "dl_doc":               "📘 DOC (Word)",
        "dl_png":               "🖼️ Image (PNG)",
        # Panic Mode
        "panic_hdr":            "🚨 1-Click Panic Mode — First 30 Minutes",
        "panic_intro":          "If you have been defrauded **right now**, follow these steps immediately. Every minute counts.",
        "panic_urgent":         "<strong>⏰ Time-Critical Actions:</strong> The first 30 minutes determine whether you can recover lost funds. Banks can reverse transactions only if reported quickly.",
        "panic_desc_lbl":       "**Briefly describe what happened (optional — for your records):**",
        "panic_desc_ph":        "e.g. I shared an OTP with someone claiming to be from HBL…",
        "panic_amt_lbl":        "Approximate amount at risk (PKR)",
        "panic_amt_ph":         "e.g. 25000",
        "panic_submit_btn":     "🚨 Generate Emergency Incident Report",
        "panic_created":        "Emergency case created — follow the steps below immediately:",
        "panic_checklist_hdr":  "### 📋 Emergency Containment Checklist",
        "panic_do_now":         "← **DO THIS NOW**",
        "panic_completed_chk":  "✅ Completed this step",
        "panic_progress_hdr":   "Containment Progress",
        "panic_steps_word":     "steps completed",
        "panic_all_done":       "<strong>🎉 All containment steps completed!</strong><br>You have done everything possible to limit the damage. Keep all case reference numbers and transaction records for FIA filing.",
        "panic_mid_done":       "⚡ <strong>Good progress</strong> — please complete remaining steps as soon as possible.",
        "panic_dl_hdr":         "#### ⬇️ Download Emergency Incident Packet",
        # Case Tracker
        "tracker_hdr":          "📋 Case Status Tracker",
        "tracker_intro":        "Enter your Case Reference ID to check the current status of your reported incident. Only your case data is shown — no other users' information is exposed.",
        "tracker_input_lbl":    "Case Reference ID",
        "tracker_ph":           "e.g. FRD-2026-AB12CD",
        "tracker_btn":          "🔍 Look Up Case",
        "tracker_empty_warn":   "Please enter a valid Case Reference ID.",
        "tracker_not_found":    "Case not found. Please check the reference ID from your evidence packet.",
        "tracker_case_lbl":     "📁 Case:",
        "tracker_status_lbl":   "Status",
        "tracker_risk_lvl":     "Risk Level",
        "tracker_risk_score":   "Risk Score",
        "tracker_scam_type":    "Scam Type",
        "tracker_reported_at":  "Reported At",
        "tracker_lang_lbl":     "Language",
        "tracker_notes_lbl":    "Reviewer Notes:",
        "tracker_redl_hdr":     "#### ⬇️ Re-download Evidence Packet",
        "tracker_hint":         "💡 Case reference IDs are found in your downloaded Evidence Packet (format: FRD-YYYY-XXXXXX or PANIC-YYYY-XXXXXX)",
    },
    "ur": {
        "title":                "🛡️ فراڈ رسپانس ڈیسک",
        "subtitle":             "پاکستان کا ڈیجیٹل فراڈ روک تھام، شناخت اور ثبوت پلیٹ فارم",
        "tab_scanner":          "🔍 فراڈ اسکینر",
        "tab_panic":            "🚨 ہنگامی موڈ",
        "tab_tracker":          "📋 کیس ٹریکر",
        "tab_admin":            "🔐 ایڈمن پورٹل",
        "scan_title":           "مشکوک پیغام یا لنک چسپاں کریں یا اسکرین شاٹ اپ لوڈ کریں",
        "scan_btn":             "🔍 فراڈ کی جانچ کریں",
        "sample_title":         "نمونہ فراڈ آزمائیں",
        "sample_note":          "⚠️ یہ صرف جانچ کے لیے حقیقی طرز کے فراڈ پیغامات کی مثالیں ہیں۔",
        "scam_samples_lbl":     "**فراڈ کے نمونے:**",
        "legit_samples_lbl":    "**درست پیغامات (جن کا اسکور کم / محفوظ ہونا چاہیے):**",
        "ocr_title":            "📸 اسکرین شاٹ / تصویر اسکین کریں (OCR)",
        "ocr_caption":          "SMS، WhatsApp یا ای میل کا اسکرین شاٹ اپ لوڈ کریں تاکہ متن نکال کر فراڈ کی جانچ کی جا سکے۔",
        "ocr_extract_btn":      "🔎 متن نکالیں اور اسکینر میں لوڈ کریں",
        "ocr_spinner":          "اسکرین شاٹ سے متن پڑھا جا رہا ہے…",
        "ocr_uploaded_cap":     "اپ لوڈ کیا گیا اسکرین شاٹ",
        "ocr_empty_warn":       "اس تصویر میں کوئی پڑھنے کے قابل متن نہیں ملا۔ صاف اور روشن اسکرین شاٹ آزمائیں۔",
        "ocr_success":          "متن نکل آیا ہے! نیچے دیکھیں اور **فراڈ کی جانچ کریں** پر کلک کریں۔",
        "placeholder":          "مشکوک SMS، WhatsApp پیغام، ای میل یا لنک یہاں چسپاں کریں…",
        "chars_label":          "حروف",
        "empty_input_warn":     "براہ کرم پہلے کوئی پیغام چسپاں کریں یا اسکرین شاٹ اسکین کریں۔",
        "scanning_spinner":     "🔍 6 مراحل پر مشتمل فراڈ جانچ جاری ہے…",
        "rate_limit_err":       "⏱️ حد پوری ہو گئی ہے۔ دوبارہ اسکین کرنے سے پہلے 60 سیکنڈ انتظار کریں۔",
        "injection_warn":       "⚠️ خطرناک کمانڈ بلاک کی گئی",
        "injection_desc":       "اس پیغام میں AI سسٹم کو ہیک کرنے کی کوشش شامل تھی۔ اسے بلاک کر دیا گیا اور جانچ محفوظ طریقے سے مکمل ہوئی۔",
        "case_ref_lbl":         "کیس ریفرنس:",
        "pipeline_lbl":         "طریقہ:",
        "pipeline_llm":         "Groq LLM",
        "pipeline_rule":        "رول بیسڈ بیک اپ",
        "fraud_detected":       "🚨 فراڈ / دھوکہ دہی پکڑی گئی",
        "confidence_lbl":       "یقین:",
        "scam_type_lbl":        "فراڈ کی قسم:",
        "safe_msg":             "✅ یہ پیغام محفوظ لگتا ہے۔ کوئی بڑا خطرہ نہیں ملا۔",
        "score_lbl":            "اسکور:",
        "breakdown_hdr":        "#### 📊 خطرے کے اسکور کی تفصیل",
        "risk_score":           "خطرے کا مجموعی اسکور",
        "ml_score":             "ML امکان",
        "url_score":            "URL خطرے کا اسکور",
        "red_flags":            "🚩 خطرے کی علامات",
        "url_analysis_lbl":     "**🔗 لنک (URL) کا تجزیہ:**",
        "containment":          "🛡️ حفاظتی اقدامات",
        "escalation_lbl":       "**🏛️ شکایت کے اگلے مراحل:**",
        "pii_summary":          "🔒 ذاتی معلومات کی حفاظت",
        "pii_redacted_txt":     "بار ذاتی معلومات AI کو بھیجنے سے پہلے چھپائی گئیں",
        "pii_preview_cap":      "🔒 AI کو بھیجا گیا محفوظ (چھپا ہوا) پیغام:",
        "no_pii_msg":           "🔒 اس پیغام میں کوئی ذاتی معلومات نہیں ملیں۔",
        "ai_analysis_lbl":      "AI تجزیہ:",
        "download_hdr":         "#### 📄 شکایت کی ثبوت فائل ڈاؤن لوڈ کریں",
        "preview_btn":          "👁️ ثبوت فائل دیکھیں",
        "dl_txt":               "📄 TXT",
        "dl_pdf":               "📕 PDF",
        "dl_doc":               "📘 DOC (Word)",
        "dl_png":               "🖼️ تصویر (PNG)",
        # Panic Mode
        "panic_hdr":            "🚨 ہنگامی موڈ — پہلے 30 منٹ",
        "panic_intro":          "اگر آپ ابھی فراڈ کا شکار ہوئے ہیں، تو یہ اقدامات فوری اٹھائیں۔ ہر منٹ قیمتی ہے۔",
        "panic_urgent":         "<strong>⏰ فوری اقدامات:</strong> پہلے 30 منٹ بہت اہم ہیں تاکہ رقم بچائی یا واپس لی جا سکے۔",
        "panic_desc_lbl":       "**مختصراً بتائیں کیا ہوا (اختیاری — آپ کے ریکارڈ کے لیے):**",
        "panic_desc_ph":        "مثال: میں نے غلطی سے HBL کے نام سے کال کرنے والے کو OTP بتا دیا…",
        "panic_amt_lbl":        "اندازاً کتنی رقم خطرے میں ہے (PKR)",
        "panic_amt_ph":         "مثال: 25000",
        "panic_submit_btn":     "🚨 ہنگامی رپورٹ بنائیں",
        "panic_created":        "ہنگامی کیس بن گیا ہے — نیچے دیے گئے اقدامات فوراً کریں:",
        "panic_checklist_hdr":  "### 📋 ہنگامی حفاظتی چیک لسٹ",
        "panic_do_now":         "← **یہ ابھی کریں**",
        "panic_completed_chk":  "✅ یہ قدم مکمل کر لیا",
        "panic_progress_hdr":   "پیش رفت",
        "panic_steps_word":     "اقدامات مکمل",
        "panic_all_done":       "<strong>🎉 تمام حفاظتی اقدامات مکمل ہو گئے!</strong><br>آپ نے نقصان محدود کرنے کے لیے سب ضروری کام کر لیے ہیں۔ تمام ریفرنس نمبر اور ثبوت FIA شکایت کے لیے محفوظ رکھیں۔",
        "panic_mid_done":       "⚡ <strong>اچھی پیش رفت</strong> — براہ کرم باقی اقدامات بھی جلد مکمل کریں۔",
        "panic_dl_hdr":         "#### ⬇️ ہنگامی رپورٹ ڈاؤن لوڈ کریں",
        # Case Tracker
        "tracker_hdr":          "📋 کیس اسٹیٹس ٹریکر",
        "tracker_intro":        "اپنے کیس کی موجودہ حالت جاننے کے لیے کیس ریفرنس نمبر درج کریں۔ صرف آپ کے کیس کی معلومات دکھائی جائیں گی۔",
        "tracker_input_lbl":    "کیس ریفرنس آئی ڈی",
        "tracker_ph":           "مثال: FRD-2026-AB12CD",
        "tracker_btn":          "🔍 کیس تلاش کریں",
        "tracker_empty_warn":   "براہ کرم درست کیس ریفرنس نمبر درج کریں۔",
        "tracker_not_found":    "کیس نہیں ملا۔ براہ کرم اپنی ثبوت فائل سے ریفرنس نمبر دوبارہ چیک کریں۔",
        "tracker_case_lbl":     "📁 کیس:",
        "tracker_status_lbl":   "حالت",
        "tracker_risk_lvl":     "خطرے کی سطح",
        "tracker_risk_score":   "خطرے کا اسکور",
        "tracker_scam_type":    "فراڈ کی قسم",
        "tracker_reported_at":  "رپورٹ کا وقت",
        "tracker_lang_lbl":     "زبان",
        "tracker_notes_lbl":    "ریویور کے نوٹس:",
        "tracker_redl_hdr":     "#### ⬇️ ثبوت فائل دوبارہ ڈاؤن لوڈ کریں",
        "tracker_hint":         "💡 کیس ریفرنس نمبر آپ کی ڈاؤن لوڈ کی گئی ثبوت فائل میں موجود ہوتا ہے (فارمیٹ: FRD-YYYY-XXXXXX یا PANIC-YYYY-XXXXXX)",
    },
    "roman_ur": {
        "title":                "🛡️ FraudResponse Desk",
        "subtitle":             "Pakistan ka Digital Fraud Check aur Evidence Platform",
        "tab_scanner":          "🔍 Fraud Check",
        "tab_panic":            "🚨 Panic Mode",
        "tab_tracker":          "📋 Case Track Karein",
        "tab_admin":            "🔐 Admin Portal",
        "scan_title":           "Shuk Wala Message, Link Paste Karein ya Screenshot Upload Karein",
        "scan_btn":             "🔍 Check Karein",
        "sample_title":         "Koi Sample Scam Test Karein",
        "sample_note":          "⚠️ Yeh sirf test karne ke liye fake/sample scam messages hain.",
        "scam_samples_lbl":     "**Scam Samples:**",
        "legit_samples_lbl":    "**Sahi / Safe Samples (in ka score kam aana chahiye):**",
        "ocr_title":            "📸 Screenshot / Image Scan Karein (OCR)",
        "ocr_caption":          "SMS, WhatsApp ya email ka screenshot upload karein taake text nikal kar fraud check ho sake.",
        "ocr_extract_btn":      "🔎 Text Nikalein aur Scanner Mein Dalein",
        "ocr_spinner":          "Screenshot se text parha ja raha hai…",
        "ocr_uploaded_cap":     "Upload Kiya Hua Screenshot",
        "ocr_empty_warn":       "Is image mein parhne layak text nahi mila. Thora saaf screenshot try karein.",
        "ocr_success":          "Text nikal aaya! Neeche dekh kar **Check Karein** button dabayein.",
        "placeholder":          "Shuk wala SMS, WhatsApp message, email ya link yahan paste karein…",
        "chars_label":          "haroof",
        "empty_input_warn":     "Pehle koi message paste karein ya screenshot scan karein.",
        "scanning_spinner":     "🔍 6-step fraud check chal raha hai…",
        "rate_limit_err":       "⏱️ Limit poori ho gayi hai. Dobara check karne se pehle 60 second wait karein.",
        "injection_warn":       "⚠️ Galat Command Block Kar Di Gayi",
        "injection_desc":       "Is message mein AI system ko hijacking/galat instruction dene ki koshish thi. Woh block ho gayi aur check safely poora hua.",
        "case_ref_lbl":         "Case Reference:",
        "pipeline_lbl":         "System:",
        "pipeline_llm":         "Groq LLM",
        "pipeline_rule":        "Rule-Based Backup",
        "fraud_detected":       "🚨 FRAUD / SCAM PAKRA GAYA",
        "confidence_lbl":       "Confidence:",
        "scam_type_lbl":        "Scam ki qisam:",
        "safe_msg":             "✅ Yeh message safe lag raha hai. Koi bara risk nahi mila.",
        "score_lbl":            "Score:",
        "breakdown_hdr":        "#### 📊 Risk Score Ki Detail",
        "risk_score":           "Total Risk Score",
        "ml_score":             "ML Risk Chance",
        "url_score":            "Link Risk Score",
        "red_flags":            "🚩 Khatre Ki Nishaniyan",
        "url_analysis_lbl":     "**🔗 Link (URL) Check:**",
        "containment":          "🛡️ Ab Kya Karein (Safety Steps)",
        "escalation_lbl":       "**🏛️ Complaint Kahan Karein:**",
        "pii_summary":          "🔒 Aap Ki Private Details Hide Ki Gayi",
        "pii_redacted_txt":     "baar private details AI ko bhejne se pehle hide ki gayi",
        "pii_preview_cap":      "🔒 AI ko bheja gaya safe (hide kiya hua) message:",
        "no_pii_msg":           "🔒 Is message mein koi private detail nahi mili.",
        "ai_analysis_lbl":      "AI Analysis:",
        "download_hdr":         "#### 📄 Complaint Evidence File Download Karein",
        "preview_btn":          "👁️ Evidence File Dekhein",
        "dl_txt":               "📄 TXT",
        "dl_pdf":               "📕 PDF",
        "dl_doc":               "📘 DOC (Word)",
        "dl_png":               "🖼️ Image (PNG)",
        # Panic Mode
        "panic_hdr":            "🚨 Panic Mode — Pehle 30 Minute",
        "panic_intro":          "Agar aap ke saath abhi fraud hua hai, to foran yeh steps karein. Har minute important hai.",
        "panic_urgent":         "<strong>⏰ Fori Steps:</strong> Pehle 30 minute bohot zaroori hain — jaldi report karne se bank transaction rok sakta hai.",
        "panic_desc_lbl":       "**Short mein likhein kya hua (optional — aap ke record ke liye):**",
        "panic_desc_ph":        "Maslan: Maine ghalti se HBL ke naam se call karne wale ko OTP bata diya…",
        "panic_amt_lbl":        "Andazan kitni raqam risk par hai (PKR)",
        "panic_amt_ph":         "Maslan: 25000",
        "panic_submit_btn":     "🚨 Emergency Report Banayein",
        "panic_created":        "Emergency case ban gaya — neeche diye gaye steps foran karein:",
        "panic_checklist_hdr":  "### 📋 Emergency Safety Checklist",
        "panic_do_now":         "← **YEH ABHI KAREIN**",
        "panic_completed_chk":  "✅ Yeh step kar liya",
        "panic_progress_hdr":   "Progress",
        "panic_steps_word":     "steps poore",
        "panic_all_done":       "<strong>🎉 Saare safety steps complete ho gaye!</strong><br>Aap ne nuqsan rokne ke liye sab zaroori kaam kar liye. Reference number aur screenshots FIA complaint ke liye save rakhein.",
        "panic_mid_done":       "⚡ <strong>Acha ja raha hai</strong> — baqi steps bhi jaldi pooray karein.",
        "panic_dl_hdr":         "#### ⬇️ Emergency Report Download Karein",
        # Case Tracker
        "tracker_hdr":          "📋 Case Status Track Karein",
        "tracker_intro":        "Apne case ka status dekhne ke liye Case Reference ID dalein. Sirf aap ka case show hoga.",
        "tracker_input_lbl":    "Case Reference ID",
        "tracker_ph":           "Maslan: FRD-2026-AB12CD",
        "tracker_btn":          "🔍 Case Check Karein",
        "tracker_empty_warn":   "Meharbani kar ke sahi Case Reference ID likhein.",
        "tracker_not_found":    "Case nahi mila. Evidence file se Reference ID dobara check karein.",
        "tracker_case_lbl":     "📁 Case:",
        "tracker_status_lbl":   "Status",
        "tracker_risk_lvl":     "Risk Level",
        "tracker_risk_score":   "Risk Score",
        "tracker_scam_type":    "Scam Type",
        "tracker_reported_at":  "Report Time",
        "tracker_lang_lbl":     "Zuban",
        "tracker_notes_lbl":    "Reviewer Notes:",
        "tracker_redl_hdr":     "#### ⬇️ Evidence File Dobara Download Karein",
        "tracker_hint":         "💡 Case Reference ID aap ki download ki hui Evidence File mein hoti hai (format: FRD-YYYY-XXXXXX ya PANIC-YYYY-XXXXXX)",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE SCAM MESSAGES
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_SCAMS = {
    "OTP Phishing (EN)": (
        "URGENT: Your JazzCash account has been blocked due to suspicious activity. "
        "Send OTP 7823 to 03001234567 immediately to restore access or your wallet "
        "will be permanently closed. Click: http://jazzcash-verify.xyz/restore",
        "en"
    ),
    "Wallet Block (اردو)": (
        "آپ کی Easypaisa والٹ معطل ہو گئی ہے۔ 24 گھنٹے میں http://easypaisa.top پر جا کر "
        "اپنا CNIC 35201-1234567-9 اور OTP 4421 درج کریں ورنہ رقم ضائع ہو جائے گی۔",
        "ur"
    ),
    "BISP Spoof (Roman Urdu)": (
        "BISP Kafaalat: Aapka 9000 rupay ka inam ready hai. Fori tasdeeq ke liye "
        "CNIC 42101-9876543-2 aur mobile number 03451234567 bhejein 8171 par. "
        "Warna payment cancel ho jayegi.",
        "roman_ur"
    ),
    "Utility Scam (EN)": (
        "WAPDA ALERT: Your electricity connection will be DISCONNECTED within 2 hours "
        "due to unpaid bill of PKR 3,500. Pay NOW at http://wapda-pay.xyz or call "
        "0300-9999999 to avoid disconnection.",
        "en"
    ),
    "Job Scam (Roman Urdu)": (
        "Online job available: Ghar baithe 50,000 rupay kamayein. Registration ke liye "
        "2000 rupay JazzCash par 03121234567 ko bhejein. No experience needed. "
        "Ref: http://job-pk.xyz/register",
        "roman_ur"
    ),
    "SIM Swap (EN)": (
        "Jazz: Your SIM swap request has been received. If this was not you, IMMEDIATELY "
        "share OTP code 5577 to our agent at 03009876543 to cancel the request and "
        "protect your number.",
        "en"
    ),
}

LEGIT_SAMPLES = {
    "✅ Legit Bank SMS (EN)": (
        "HBL: Your account ending 4521 has been credited with PKR 85,000 (Salary). "
        "Available balance: PKR 92,340. If not recognized, call 111-111-425.",
        "en"
    ),
    "✅ Legit OTP (اردو)": (
        "آپ کا HBL انٹرنیٹ بینکنگ OTP 7823 ہے۔ 5 منٹ کے لیے درست ہے۔ "
        "کسی کے ساتھ شیئر نہ کریں۔",
        "ur"
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# LOGIN THROTTLING (H2 FIX)
# ─────────────────────────────────────────────────────────────────────────────
_LOGIN_ATTEMPTS: dict = {}
_MAX_LOGIN_ATTEMPTS = 5
_LOCKOUT_SECONDS = 300  # 5 minutes


def _is_login_locked(username: str) -> bool:
    now = time.time()
    key = username.lower()
    attempts = [t for t in _LOGIN_ATTEMPTS.get(key, []) if now - t < _LOCKOUT_SECONDS]
    _LOGIN_ATTEMPTS[key] = attempts
    return len(attempts) >= _MAX_LOGIN_ATTEMPTS


def _record_failed_login(username: str) -> None:
    key = username.lower()
    _LOGIN_ATTEMPTS.setdefault(key, []).append(time.time())


def _clear_login_attempts(username: str) -> None:
    _LOGIN_ATTEMPTS.pop(username.lower(), None)


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-FORMAT REPORT GENERATORS (TXT / PDF / DOCX / PNG)
# ─────────────────────────────────────────────────────────────────────────────
def _build_pdf_bytes(text: str, case_ref: str) -> bytes:
    """Generate a clean PDF report from the evidence packet text."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, f"FraudResponse Desk - Evidence Report ({case_ref})", ln=True)
    pdf.ln(3)
    pdf.set_font("Courier", size=9)
    safe_text = text.encode("latin-1", "replace").decode("latin-1")
    for line in safe_text.splitlines():
        wrapped = textwrap.wrap(line, width=95) if line.strip() else [""]
        for wline in wrapped:
            pdf.cell(0, 5, wline, ln=True)
    return bytes(pdf.output())


def _build_docx_bytes(text: str, case_ref: str) -> bytes:
    """Generate a Word (.docx) report from the evidence packet text."""
    doc = Document()
    doc.add_heading(f"FraudResponse Desk — Evidence Report ({case_ref})", level=1)
    doc.add_paragraph(
        "Generated for personal records and official cybercrime reporting."
    )
    for line in text.splitlines():
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _build_png_bytes(text: str, case_ref: str, risk_level: str = "", score: float = None) -> bytes:
    """Generate a clean PNG summary card image of the evidence packet."""
    width = 1000
    line_height = 24
    padding = 36

    lines = []
    for raw_line in text.splitlines():
        wrapped = textwrap.wrap(raw_line, width=95) if raw_line.strip() else [""]
        lines.extend(wrapped)
    lines = lines[:75]

    header_h = 95
    height = header_h + padding * 2 + max(len(lines), 10) * line_height
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    bar_color = "#C0392B" if (score is not None and score >= 50) else "#1A1A2E"
    draw.rectangle([(0, 0), (width, header_h)], fill=bar_color)

    try:
        font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
        font_sub = ImageFont.truetype("DejaVuSans.ttf", 16)
        font_body = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = font_title
        font_body = font_title

    draw.text((padding, 22), f"FraudResponse Desk  |  {case_ref}", fill="#FFFFFF", font=font_title)
    subtitle = "Digital Fraud Evidence Report"
    if risk_level and score is not None:
        subtitle = f"Risk Level: {risk_level}   |   Score: {score:.1f}/100"
    draw.text((padding, 60), subtitle, fill="#FDEBD0", font=font_sub)

    y = header_h + padding
    for line in lines:
        draw.text((padding, y), line, fill="#1A1A2E", font=font_body)
        y += line_height

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def _render_download_buttons(text: str, case_ref: str, key_prefix: str, risk_level: str = "", score: float = None):
    """Render TXT, PDF, DOCX, and PNG download buttons in a single neat row."""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.download_button(
            label=t("dl_txt"),
            data=text.encode("utf-8"),
            file_name=f"{case_ref}_evidence.txt",
            mime="text/plain",
            key=f"{key_prefix}_txt",
            use_container_width=True,
        )
    with c2:
        if HAS_FPDF:
            st.download_button(
                label=t("dl_pdf"),
                data=_build_pdf_bytes(text, case_ref),
                file_name=f"{case_ref}_evidence.pdf",
                mime="application/pdf",
                key=f"{key_prefix}_pdf",
                use_container_width=True,
            )
        else:
            st.button("📕 PDF (install fpdf2)", disabled=True, key=f"{key_prefix}_pdf_na", use_container_width=True)
    with c3:
        if HAS_DOCX:
            st.download_button(
                label=t("dl_doc"),
                data=_build_docx_bytes(text, case_ref),
                file_name=f"{case_ref}_evidence.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                key=f"{key_prefix}_docx",
                use_container_width=True,
            )
        else:
            st.button("📘 DOC (install python-docx)", disabled=True, key=f"{key_prefix}_doc_na", use_container_width=True)
    with c4:
        if HAS_PIL:
            st.download_button(
                label=t("dl_png"),
                data=_build_png_bytes(text, case_ref, risk_level=risk_level, score=score),
                file_name=f"{case_ref}_evidence.png",
                mime="image/png",
                key=f"{key_prefix}_png",
                use_container_width=True,
            )
        else:
            st.button("🖼️ PNG (install pillow)", disabled=True, key=f"{key_prefix}_png_na", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# OCR HELPER (SCREENSHOT / IMAGE SCANNER)
# ─────────────────────────────────────────────────────────────────────────────
def _extract_text_from_image(uploaded_file) -> tuple[str, str]:
    """Extract text from an uploaded screenshot/image using Tesseract OCR."""
    if not HAS_PIL:
        return "", "Pillow is not installed. Add `pillow` to requirements.txt."
    if not HAS_TESSERACT:
        return "", "pytesseract is not installed. Add `pytesseract` to requirements.txt."
    try:
        image = Image.open(uploaded_file).convert("RGB")
        text = pytesseract.image_to_string(image)
        return text.strip(), ""
    except pytesseract.TesseractNotFoundError:
        return "", (
            "Tesseract OCR engine is not installed on this machine. "
            "On Streamlit Community Cloud, add `tesseract-ocr` to `packages.txt` and redeploy."
        )
    except Exception as exc:
        return "", f"Could not read text from image: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def t(key: str) -> str:
    """Translate a key to the current language."""
    lang = st.session_state.get("language", "en")
    return I18N.get(lang, I18N["en"]).get(key, key)


def _risk_badge(level: str) -> str:
    safe_level = html.escape(str(level))
    css = {
        "CRITICAL": "badge-critical",
        "HIGH":     "badge-high",
        "MEDIUM":   "badge-medium",
        "LOW":      "badge-low",
        "SAFE":     "badge-safe",
    }.get(str(level), "badge-low")
    return f'<span class="{css}">{safe_level}</span>'


def _gauge_chart(score: float, title: str) -> go.Figure:
    """Plotly gauge chart for risk score display."""
    color = (
        "#C0392B" if score >= 80 else
        "#E67E22" if score >= 60 else
        "#F1C40F" if score >= 35 else
        "#27AE60"
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 0.85]},
        title={"text": title, "font": {"size": 15, "color": "#1A1A2E"}},
        number={"suffix": "/100", "font": {"size": 26, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#555"},
            "bar": {"color": color},
            "bgcolor": "white",
            "borderwidth": 1,
            "bordercolor": "#CCC",
            "steps": [
                {"range": [0, 35],  "color": "#D5F5E3"},
                {"range": [35, 60], "color": "#FEF9E7"},
                {"range": [60, 80], "color": "#FDEBD0"},
                {"range": [80, 100],"color": "#FADBD8"},
            ],
            "threshold": {
                "line": {"color": "#1A1A2E", "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        height=245,
        margin=dict(l=20, r=20, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _bar_chart(ml_score: float, url_score: float) -> go.Figure:
    """Side-by-side bar for ML vs URL score."""
    fig = go.Figure(data=[
        go.Bar(
            name="ML Model",
            x=["ML Probability", "URL Risk Score"],
            y=[ml_score, url_score],
            marker_color=["#2980B9", "#C0392B"],
            text=[f"{ml_score:.1f}", f"{url_score:.1f}"],
            textposition="outside",
        )
    ])
    fig.update_layout(
        height=200,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis=dict(range=[0, 110]),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F9FAFB",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero-header">
  <h1>{t('title')}</h1>
  <p>{t('subtitle')}</p>
</div>
""", unsafe_allow_html=True)

# Language switcher row (clean labels — no flag codes like PK/UA)
col_lang1, col_lang2, col_lang3, col_spacer = st.columns([1.2, 1.2, 1.4, 5.2])
with col_lang1:
    if st.button("English", use_container_width=True,
                 type="primary" if st.session_state.language == "en" else "secondary"):
        st.session_state.language = "en"
        st.rerun()
with col_lang2:
    if st.button("اردو", use_container_width=True,
                 type="primary" if st.session_state.language == "ur" else "secondary"):
        st.session_state.language = "ur"
        st.rerun()
with col_lang3:
    if st.button("Roman Urdu", use_container_width=True,
                 type="primary" if st.session_state.language == "roman_ur" else "secondary"):
        st.session_state.language = "roman_ur"
        st.rerun()

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    t("tab_scanner"),
    t("tab_panic"),
    t("tab_tracker"),
    t("tab_admin"),
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — FRAUD SCANNER & DETECTION
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader(t("scan_title"))

    # ── Sample scam buttons ──────────────────────────────────────────────
    with st.expander(f"📋 {t('sample_title')}", expanded=False):
        st.caption(t("sample_note"))
        st.markdown(t("scam_samples_lbl"))
        scam_cols = st.columns(3)
        scam_items = list(SAMPLE_SCAMS.items())
        for i, (label, (text, lang)) in enumerate(scam_items):
            with scam_cols[i % 3]:
                if st.button(label, key=f"sample_{i}", use_container_width=True):
                    st.session_state["prefill_text"] = text
                    st.session_state["prefill_lang"] = lang
                    st.rerun()

        st.markdown(t("legit_samples_lbl"))
        legit_cols = st.columns(2)
        legit_items = list(LEGIT_SAMPLES.items())
        for i, (label, (text, lang)) in enumerate(legit_items):
            with legit_cols[i % 2]:
                if st.button(label, key=f"legit_{i}", use_container_width=True):
                    st.session_state["prefill_text"] = text
                    st.session_state["prefill_lang"] = lang
                    st.rerun()

    # ── Screenshot / Image OCR Scanner ───────────────────────────────────
    with st.expander(t("ocr_title"), expanded=False):
        st.caption(t("ocr_caption"))
        uploaded_img = st.file_uploader(
            "Upload screenshot / image",
            type=["png", "jpg", "jpeg", "webp"],
            label_visibility="collapsed",
        )
        if uploaded_img is not None:
            col_img_prev, col_img_act = st.columns([1, 2])
            with col_img_prev:
                st.image(uploaded_img, caption=t("ocr_uploaded_cap"), use_container_width=True)
            with col_img_act:
                if st.button(t("ocr_extract_btn"), type="primary", use_container_width=True):
                    with st.spinner(t("ocr_spinner")):
                        extracted, err = _extract_text_from_image(uploaded_img)
                    if err:
                        st.error(err)
                    elif not extracted:
                        st.warning(t("ocr_empty_warn"))
                    else:
                        st.session_state["prefill_text"] = extracted[:2000]
                        st.success(t("ocr_success"))
                        st.rerun()

    # ── Text input (auto-loads OCR / sample text via session key) ────────
    prefill = st.session_state.pop("prefill_text", None)
    if prefill is not None:
        st.session_state["scanner_input"] = prefill

    prefill_lang = st.session_state.pop("prefill_lang", st.session_state.language)
    if prefill_lang != st.session_state.language:
        st.session_state.language = prefill_lang

    user_input = st.text_area(
        label="Message Input",
        key="scanner_input",
        height=140,
        max_chars=2000,
        placeholder=t("placeholder"),
        label_visibility="collapsed",
    )

    col_btn, col_char = st.columns([2.5, 7.5])
    with col_btn:
        analyze_clicked = st.button(
            t("scan_btn"), type="primary",
            use_container_width=True, key="analyze_btn"
        )
    with col_char:
        st.caption(f"{len(user_input)}/2000 {t('chars_label')}")

    # ── Run pipeline ─────────────────────────────────────────────────────
    if analyze_clicked:
        if not user_input.strip():
            st.warning(t("empty_input_warn"))
        else:
            with st.spinner(t("scanning_spinner")):
                result = run_pipeline(
                    raw_text=user_input,
                    language=st.session_state.language,
                    session_id=st.session_state.session_id,
                )
            st.session_state.scan_result = result

    # ── Display results ───────────────────────────────────────────────────
    result = st.session_state.get("scan_result")
    if result:
        if result.get("rate_limited"):
            st.error(t("rate_limit_err"))
            st.stop()

        hybrid_score = result.get("hybrid_score", 0)
        risk_level   = result.get("risk_level", "LOW")
        ml_result    = result.get("ml_result", {})
        url_analysis = result.get("url_analysis", {})
        agent_resp   = result.get("agent_response", {})
        masked_text  = result.get("masked_text", "")
        redact_sum   = result.get("redaction_summary", {})
        is_injection = result.get("prompt_injection_detected", False)
        case_ref     = str(result.get("case_ref", "N/A"))
        evidence_pkt = str(result.get("evidence_packet", ""))
        pipeline_src = result.get("pipeline_source", "rule_based")

        st.markdown("---")

        # ── Prompt injection alert (H4 escaped) ──────────────────────────
        if is_injection:
            safe_detail = html.escape(str(result.get("injection_detail", "")[:80]))
            st.markdown(f"""
            <div class="danger-card">
            <strong>{t('injection_warn')}</strong><br>
            {t('injection_desc')}<br>
            <small>Detail: <code>{safe_detail}</code></small>
            </div>
            """, unsafe_allow_html=True)

        # ── Case reference (H4 escaped) ──────────────────────────────────
        pipe_label = t("pipeline_llm") if pipeline_src == "groq_llm" else t("pipeline_rule")
        st.markdown(f"""
        <div class="info-card">
        📁 <strong>{t('case_ref_lbl')}</strong> <code>{html.escape(case_ref)}</code> &nbsp;|&nbsp;
        🤖 <strong>{t('pipeline_lbl')}</strong> {pipe_label}
        </div>
        """, unsafe_allow_html=True)

        # ── Verdict banner (H4 escaped) ──────────────────────────────────
        safe_scam_type = html.escape(str(agent_resp.get("detected_scam_type", "N/A")))
        if hybrid_score >= 50:
            st.markdown(f"""
            <div class="danger-card" style="text-align:center; padding:20px;">
            <span style="font-size:1.45rem; font-weight:800;">
            {t('fraud_detected')} &nbsp;{_risk_badge(risk_level)}
            </span><br>
            <span style="font-size:0.95rem;">
            {t('confidence_lbl')} {hybrid_score:.1f}/100 &nbsp;|&nbsp;
            {t('scam_type_lbl')} <strong>{safe_scam_type}</strong>
            </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="success-card" style="text-align:center; padding:20px;">
            <span style="font-size:1.25rem; font-weight:700;">
            {t('safe_msg')} &nbsp;{_risk_badge(risk_level)}
            </span><br>
            <span style="font-size:0.95rem;">{t('score_lbl')} {hybrid_score:.1f}/100</span>
            </div>
            """, unsafe_allow_html=True)

        # ── Score gauges ─────────────────────────────────────────────────
        st.markdown(t("breakdown_hdr"))
        gcol1, gcol2, gcol3 = st.columns(3)
        with gcol1:
            st.plotly_chart(
                _gauge_chart(hybrid_score, t("risk_score")),
                use_container_width=True, config={"displayModeBar": False}
            )
        with gcol2:
            ml_prob = ml_result.get("probability", 0)
            st.plotly_chart(
                _gauge_chart(ml_prob, t("ml_score")),
                use_container_width=True, config={"displayModeBar": False}
            )
        with gcol3:
            url_risk = url_analysis.get("max_url_risk_score", 0)
            st.plotly_chart(
                _gauge_chart(url_risk, t("url_score")),
                use_container_width=True, config={"displayModeBar": False}
            )

        # ── Red flags + containment ──────────────────────────────────────
        col_flags, col_steps = st.columns(2)
        with col_flags:
            st.markdown(f"**{t('red_flags')}**")
            ml_drivers = ml_result.get("risk_drivers", [])
            agent_flags = agent_resp.get("red_flags", [])
            all_flags = list(dict.fromkeys(ml_drivers + agent_flags))
            for flag in all_flags[:10]:
                st.markdown(f"- {html.escape(str(flag))}")

            if url_analysis.get("any_suspicious"):
                st.markdown(t("url_analysis_lbl"))
                for ur in url_analysis.get("url_results", []):
                    lvl = ur.get("risk_level", "SAFE")
                    safe_url = html.escape(str(ur.get("url", ""))[:60])
                    st.markdown(
                        f"- `{safe_url}` → {_risk_badge(lvl)}",
                        unsafe_allow_html=True
                    )
                    for f in ur.get("flags", [])[:3]:
                        st.caption(f"  &nbsp;&nbsp;{html.escape(str(f))}")

        with col_steps:
            st.markdown(f"**{t('containment')}**")
            containment = agent_resp.get("containment_steps", [])
            for step in containment:
                st.markdown(f"{step}")

            escalation = agent_resp.get("escalation_steps", [])
            if escalation:
                st.markdown(t("escalation_lbl"))
                for step in escalation:
                    st.markdown(f"{step}")

        # ── PII Redaction Summary ────────────────────────────────────────
        st.markdown(f"**{t('pii_summary')}**")
        if redact_sum:
            pii_col1, pii_col2 = st.columns([2, 3])
            with pii_col1:
                st.markdown("""<div class="success-card">""", unsafe_allow_html=True)
                for ptype, count in redact_sum.items():
                    st.markdown(f"✅ **{html.escape(str(ptype).upper())}**: {int(count)} {t('pii_redacted_txt')}")
                st.markdown("""</div>""", unsafe_allow_html=True)
            with pii_col2:
                st.caption(t("pii_preview_cap"))
                st.code(masked_text[:300] + ("…" if len(masked_text) > 300 else ""), language=None)
        else:
            st.markdown(f"""<div class="success-card">{t('no_pii_msg')}</div>""",
                        unsafe_allow_html=True)

        # ── AI confidence explanation ────────────────────────────────────
        conf_exp = agent_resp.get("confidence_explanation", "")
        if conf_exp:
            st.info(f"🤖 **{t('ai_analysis_lbl')}** {conf_exp}")

        # ── Evidence packet multi-format download ────────────────────────
        st.markdown("---")
        st.markdown(t("download_hdr"))
        _render_download_buttons(
            text=evidence_pkt,
            case_ref=case_ref,
            key_prefix="scan_dl",
            risk_level=risk_level,
            score=hybrid_score,
        )
        with st.expander(t("preview_btn")):
            st.markdown(
                f'<div class="evidence-box">{html.escape(evidence_pkt[:2000])}</div>',
                unsafe_allow_html=True
            )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — 1-CLICK PANIC MODE
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    lang = st.session_state.language

    st.subheader(t("panic_hdr"))
    st.markdown(t("panic_intro"))

    st.markdown(f"""
    <div class="danger-card">
    {t('panic_urgent')}
    </div>
    """, unsafe_allow_html=True)

    # ── Panic incident details ───────────────────────────────────────────
    with st.form("panic_form"):
        st.markdown(t("panic_desc_lbl"))
        panic_desc = st.text_area(
            "Incident description",
            placeholder=t("panic_desc_ph"),
            height=80,
            label_visibility="collapsed",
        )
        panic_amount = st.text_input(
            t("panic_amt_lbl"),
            placeholder=t("panic_amt_ph")
        )
        panic_submitted = st.form_submit_button(t("panic_submit_btn"), type="primary")

    if panic_submitted:
        panic_case = f"PANIC-{datetime.now(timezone.utc).year}-{uuid.uuid4().hex[:6].upper()}"
        st.session_state["panic_case_ref"] = panic_case
        st.success(f"✅ {t('panic_created')} **{panic_case}**")

    # ── Checklist ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(t("panic_checklist_hdr"))

    PANIC_STEPS = [
        {
            "id": "bank_freeze",
            "icon": "🏦",
            "title": "STEP 1 — Freeze Your Bank / Wallet Account",
            "ur_title": "قدم 1 — بینک یا والٹ اکاؤنٹ فریز کریں",
            "rom_title": "Step 1 — Bank ya Wallet Freeze Karein",
            "details": {
                "en": [
                    "📞 HBL: 111-111-425",
                    "📞 UBL: 111-825-888",
                    "📞 Bank Alfalah: 111-225-111",
                    "📞 MCB: 111-000-622",
                    "📞 Meezan Bank: 111-331-331",
                    "📞 JazzCash: 051-111-522-522",
                    "📞 Easypaisa: 0311-1111125",
                    "💡 Say: 'I am a fraud victim, please freeze my account immediately'",
                ],
                "ur": [
                    "📞 HBL: 111-111-425",
                    "📞 UBL: 111-825-888",
                    "📞 بینک الفلاح: 111-225-111",
                    "📞 MCB: 111-000-622",
                    "📞 میزان بینک: 111-331-331",
                    "📞 JazzCash: 051-111-522-522",
                    "📞 Easypaisa: 0311-1111125",
                    "💡 کہیں: 'میرے ساتھ فراڈ ہوا ہے، براہ کرم میرا اکاؤنٹ فوراً فریز کر دیں۔'",
                ],
                "roman_ur": [
                    "📞 HBL: 111-111-425",
                    "📞 UBL: 111-825-888",
                    "📞 Bank Alfalah: 111-225-111",
                    "📞 MCB: 111-000-622",
                    "📞 Meezan Bank: 111-331-331",
                    "📞 JazzCash: 051-111-522-522",
                    "📞 Easypaisa: 0311-1111125",
                    "💡 Kahein: 'Mere saath fraud hua hai, mera account foran freeze kar dein.'",
                ],
            },
            "critical": True,
        },
        {
            "id": "sim_block",
            "icon": "📲",
            "title": "STEP 2 — Block Your SIM / Telco Account",
            "ur_title": "قدم 2 — اپنی سم بلاک کروائیں",
            "rom_title": "Step 2 — Apna SIM Block Karein",
            "details": {
                "en": [
                    "📞 Jazz: 111",
                    "📞 Telenor: 345",
                    "📞 Ufone: 333",
                    "📞 Zong: 310",
                    "📞 SCOM: 7777",
                    "💡 If SIM is swapped: Visit telco franchise with CNIC immediately",
                ],
                "ur": [
                    "📞 Jazz: 111",
                    "📞 Telenor: 345",
                    "📞 Ufone: 333",
                    "📞 Zong: 310",
                    "📞 SCOM: 7777",
                    "💡 اگر سم بند یا تبدیل ہو گئی ہے تو شناختی کارڈ لے کر فوراً فرنچائز جائیں۔",
                ],
                "roman_ur": [
                    "📞 Jazz: 111",
                    "📞 Telenor: 345",
                    "📞 Ufone: 333",
                    "📞 Zong: 310",
                    "📞 SCOM: 7777",
                    "💡 Agar SIM swap/band ho gaya hai to CNIC le kar foran franchise jayein.",
                ],
            },
            "critical": True,
        },
        {
            "id": "device_lockdown",
            "icon": "🔐",
            "title": "STEP 3 — Device & Account Lockdown",
            "ur_title": "قدم 3 — فون اور اکاؤنٹ محفوظ / لاک کریں",
            "rom_title": "Step 3 — Phone aur Account Lock Karein",
            "details": {
                "en": [
                    "🔑 Change all banking app PINs and passwords immediately",
                    "📱 Enable 2FA on all financial apps",
                    "🛑 Log out all sessions on banking apps",
                    "📧 Change email password linked to banking accounts",
                    "💡 If device is compromised: perform factory reset",
                ],
                "ur": [
                    "🔑 تمام بینکنگ ایپس کے PIN اور پاس ورڈ فوراً تبدیل کریں",
                    "📱 تمام مالی ایپس پر 2FA آن کریں",
                    "🛑 بینکنگ ایپس سے تمام سیشنز لاگ آؤٹ کریں",
                    "📧 بینک سے منسلک ای میل کا پاس ورڈ تبدیل کریں",
                    "💡 اگر فون ہیک لگے تو فیکٹری ری سیٹ کر دیں",
                ],
                "roman_ur": [
                    "🔑 Sab banking apps ke PIN aur password foran badal dein",
                    "📱 Sab finance apps par 2FA on karein",
                    "🛑 Banking apps se sab sessions log out karein",
                    "📧 Bank se juri email ka password badal dein",
                    "💡 Agar phone hack lagay to factory reset kar dein",
                ],
            },
            "critical": False,
        },
        {
            "id": "pta_complaint",
            "icon": "🏛️",
            "title": "STEP 4 — File PTA Complaint",
            "ur_title": "قدم 4 — پی ٹی اے میں شکایت درج کریں",
            "rom_title": "Step 4 — PTA Complaint Karein",
            "details": {
                "en": [
                    "🌐 Portal: complaints.pta.gov.pk",
                    "📞 Helpline: 0800-55055 (toll-free, 24/7)",
                    "📋 Report the fraudulent phone number and message",
                    "💡 PTA can block scam numbers within hours",
                ],
                "ur": [
                    "🌐 پورٹل: complaints.pta.gov.pk",
                    "📞 ہیلپ لائن: 0800-55055 (مفت، 24/7)",
                    "📋 فراڈ کرنے والے فون نمبر اور پیغام کی رپورٹ کریں",
                    "💡 PTA مشکوک نمبروں کو چند گھنٹوں میں بلاک کر سکتا ہے",
                ],
                "roman_ur": [
                    "🌐 Portal: complaints.pta.gov.pk",
                    "📞 Helpline: 0800-55055 (muft, 24/7)",
                    "📋 Scam phone number aur message report karein",
                    "💡 PTA scam numbers ko chand ghanton mein block kar sakta hai",
                ],
            },
            "critical": False,
        },
        {
            "id": "fia_complaint",
            "icon": "⚖️",
            "title": "STEP 5 — File FIA / NCCIA Cybercrime Report",
            "ur_title": "قدم 5 — ایف آئی اے سائبر کرائم رپورٹ",
            "rom_title": "Step 5 — FIA Cybercrime Report Karein",
            "details": {
                "en": [
                    "🌐 Online: complaint.fia.gov.pk",
                    "📞 Helpline: 051-9106384",
                    "📧 Email: complaints@fia.gov.pk",
                    "🏢 Visit: FIA Cybercrime Wing (nearest city)",
                    "📄 Bring: CNIC, screenshots, transaction proof, case reference number",
                ],
                "ur": [
                    "🌐 آن لائن: complaint.fia.gov.pk",
                    "📞 ہیلپ لائن: 051-9106384",
                    "📧 ای میل: complaints@fia.gov.pk",
                    "🏢 قریب ترین FIA سائبر کرائم ونگ تشریف لے جائیں",
                    "📄 ساتھ لائیں: شناختی کارڈ، اسکرین شاٹس، ٹرانزیکشن رسید، اور کیس ریفرنس نمبر",
                ],
                "roman_ur": [
                    "🌐 Online: complaint.fia.gov.pk",
                    "📞 Helpline: 051-9106384",
                    "📧 Email: complaints@fia.gov.pk",
                    "🏢 Qareeb tareen FIA Cybercrime Wing jayein",
                    "📄 Saath le jayein: CNIC, screenshots, transaction proof, case reference number",
                ],
            },
            "critical": False,
        },
    ]

    for step in PANIC_STEPS:
        step_id = step["id"]
        done = st.session_state.panic_checks.get(step_id, False)

        if lang == "ur":
            title_display = step["ur_title"]
        elif lang == "roman_ur":
            title_display = step["rom_title"]
        else:
            title_display = step["title"]

        with st.expander(
            f"{'✅' if done else step['icon']} {title_display} {t('panic_do_now') if step['critical'] and not done else ''}",
            expanded=not done and step["critical"],
        ):
            step_details = step["details"].get(lang, step["details"]["en"])
            for detail in step_details:
                st.markdown(f"&nbsp;&nbsp;{detail}")

            checked = st.checkbox(
                t("panic_completed_chk"),
                value=done,
                key=f"panic_check_{step_id}",
            )
            if checked != done:
                st.session_state.panic_checks[step_id] = checked
                st.rerun()

    # ── Progress bar ──────────────────────────────────────────────────────
    total = len(PANIC_STEPS)
    done_count = sum(1 for s in PANIC_STEPS if st.session_state.panic_checks.get(s["id"], False))
    pct = done_count / total

    st.markdown("---")
    st.markdown(f"### 📈 {t('panic_progress_hdr')}: {done_count}/{total} {t('panic_steps_word')}")
    st.progress(pct)

    if done_count == total:
        st.balloons()
        st.markdown(f"""
        <div class="success-card">
        {t('panic_all_done')}
        </div>
        """, unsafe_allow_html=True)
    elif done_count >= 2:
        st.markdown(f"""
        <div class="warn-card">
        {t('panic_mid_done')}
        </div>
        """, unsafe_allow_html=True)

    # ── Emergency incident packet multi-format download ──────────────────
    if "panic_case_ref" in st.session_state:
        pcase = st.session_state["panic_case_ref"]
        completed = [s["title"] for s in PANIC_STEPS
                     if st.session_state.panic_checks.get(s["id"], False)]
        pending   = [s["title"] for s in PANIC_STEPS
                     if not st.session_state.panic_checks.get(s["id"], False)]
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        panic_packet = f"""
FRAUDRESPONSE DESK — EMERGENCY INCIDENT PACKET
===============================================
Case Reference : {pcase}
Generated At   : {ts} UTC

COMPLETED STEPS:
{chr(10).join('  [DONE] ' + s for s in completed) or '  None yet'}

PENDING STEPS:
{chr(10).join('  [PENDING] ' + s for s in pending) or '  All done!'}

EMERGENCY CONTACTS:
  HBL: 111-111-425  |  UBL: 111-825-888
  JazzCash: 051-111-522-522
  Jazz: 111  |  Telenor: 345  |  Ufone: 333
  PTA: 0800-55055 (toll-free)
  FIA: complaint.fia.gov.pk | 051-9106384

This packet is for your personal records and law enforcement use.
FraudResponse Desk — Built for Pakistan
"""
        st.markdown(t("panic_dl_hdr"))
        _render_download_buttons(
            text=panic_packet,
            case_ref=pcase,
            key_prefix="panic_dl",
        )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — CASE TRACKER (User View)
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader(t("tracker_hdr"))
    st.markdown(t("tracker_intro"))

    with st.form("tracker_form"):
        case_input = st.text_input(
            t("tracker_input_lbl"),
            placeholder=t("tracker_ph"),
            max_chars=25,
        )
        track_btn = st.form_submit_button(t("tracker_btn"), type="primary")

    if track_btn:
        clean_ref = sanitize_input(case_input.strip().upper(), max_len=25)
        if not clean_ref:
            st.warning(t("tracker_empty_warn"))
        else:
            incident = get_incident_by_ref(clean_ref)
            if incident:
                status = str(incident.get("status", "Open"))
                risk   = str(incident.get("risk_level", "N/A"))
                score  = float(incident.get("risk_score", 0))
                ts     = str(incident.get("timestamp", ""))

                status_color = {
                    "Open": "#E74C3C",
                    "Under Review": "#F39C12",
                    "Escalated": "#8E44AD",
                    "Resolved": "#27AE60",
                }.get(status, "#555")

                safe_ref = html.escape(clean_ref)
                safe_status = html.escape(status)
                safe_scam = html.escape(str(incident.get("scam_type", "N/A")))
                safe_ts = html.escape(ts[:19].replace("T", " "))
                safe_lang = html.escape(str(incident.get("language", "N/A")))
                raw_notes = incident.get("reviewer_notes", "")
                notes_html = (
                    f"<br><strong>{t('tracker_notes_lbl')}</strong> {html.escape(str(raw_notes))}"
                    if raw_notes else ""
                )

                st.markdown(f"""
                <div class="info-card" style="background:#F4F6F8; border-radius:10px; padding:20px; margin-top:10px;">
                  <h3>{t('tracker_case_lbl')} <code>{safe_ref}</code></h3>
                  <table style="width:100%; font-size:1rem;">
                    <tr><td><strong>{t('tracker_status_lbl')}</strong></td>
                        <td><span style="color:{status_color}; font-weight:700;">{safe_status}</span></td></tr>
                    <tr><td><strong>{t('tracker_risk_lvl')}</strong></td>
                        <td>{_risk_badge(risk)}</td></tr>
                    <tr><td><strong>{t('tracker_risk_score')}</strong></td>
                        <td>{score:.1f}/100</td></tr>
                    <tr><td><strong>{t('tracker_scam_type')}</strong></td>
                        <td>{safe_scam}</td></tr>
                    <tr><td><strong>{t('tracker_reported_at')}</strong></td>
                        <td><code>{safe_ts} UTC</code></td></tr>
                    <tr><td><strong>{t('tracker_lang_lbl')}</strong></td>
                        <td>{safe_lang}</td></tr>
                  </table>
                  {notes_html}
                </div>
                """, unsafe_allow_html=True)

                if incident.get("evidence_packet"):
                    st.markdown(t("tracker_redl_hdr"))
                    _render_download_buttons(
                        text=incident["evidence_packet"],
                        case_ref=clean_ref,
                        key_prefix=f"track_dl_{clean_ref}",
                        risk_level=risk,
                        score=score,
                    )
            else:
                st.error(f"❌ `{clean_ref}` — {t('tracker_not_found')}")

    st.markdown("---")
    st.caption(t("tracker_hint"))


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — ADMIN / SECURITY REVIEWER PORTAL (H2 FIXED + AUDIT + EMAIL ALERTS)
# ═══════════════════════════════════════════════════════════════════════════
with tab4:

    # ── Authentication gate ───────────────────────────────────────────────
    if not st.session_state.admin_authenticated:
        st.subheader("🔐 Reviewer Login")
        st.caption("Authorized administrators only. Contact the team lead for access.")

        with st.form("login_form"):
            admin_user = st.text_input("Username", max_chars=50)
            admin_pass = st.text_input("Password", type="password", max_chars=100)
            login_btn  = st.form_submit_button("🔑 Login", type="primary")

        if login_btn:
            clean_user = sanitize_input(admin_user.strip(), max_len=50)
            if _is_login_locked(clean_user):
                append_audit_log("system", "login_blocked",
                                 details=f"user={clean_user}, reason=ui_lockout")
                send_admin_alert("login_blocked", clean_user, "Account temporarily locked (5+ attempts)")
                st.error("⏳ Too many failed attempts. Please wait 5 minutes before trying again.")
            else:
                user = authenticate_user(
                    clean_user,
                    admin_pass,  # don't sanitize password — PBKDF2 handles it
                    session_id=st.session_state.session_id,
                )
                if user and user.get("role") == "admin":
                    _clear_login_attempts(clean_user)
                    st.session_state.admin_authenticated = True
                    st.session_state.admin_user = user
                    st.success(f"✅ Welcome, **{html.escape(user['username'])}** (admin)")
                    st.rerun()
                elif user:
                    _record_failed_login(clean_user)
                    append_audit_log("system", "login_denied",
                                     details=f"user={clean_user}, reason=non_admin_role")
                    send_admin_alert("login_denied", clean_user, "Non-admin role attempted admin portal")
                    st.error("🚫 Access denied. Admin privileges are required for this portal.")
                else:
                    _record_failed_login(clean_user)
                    st.error("❌ Invalid credentials. Please try again.")

    elif (st.session_state.admin_user or {}).get("role") != "admin":
        st.session_state.admin_authenticated = False
        st.session_state.admin_user = None
        st.error("🚫 Admin role required. Please log in with an administrator account.")
        st.rerun()

    else:
        # ── Authenticated Admin UI ────────────────────────────────────────
        admin_user_info = st.session_state.admin_user or {}
        col_welcome, col_logout = st.columns([8, 1])
        with col_welcome:
            st.markdown(
                f"### 🔐 Admin Portal — Welcome, **{html.escape(str(admin_user_info.get('username','reviewer')))}** "
                f"({html.escape(str(admin_user_info.get('role','admin')))})"
            )
        with col_logout:
            if st.button("🚪 Logout"):
                st.session_state.admin_authenticated = False
                st.session_state.admin_user = None
                st.rerun()

        # ── KPI Metrics ───────────────────────────────────────────────────
        kpi = get_kpi_metrics()
        st.markdown("#### 📊 Platform KPIs")
        kc1, kc2, kc3, kc4, kc5 = st.columns(5)

        def _kpi_card(col, number, label):
            with col:
                st.markdown(f"""
                <div class="kpi-card">
                  <div class="kpi-number">{html.escape(str(number))}</div>
                  <div class="kpi-label">{html.escape(str(label))}</div>
                </div>
                """, unsafe_allow_html=True)

        _kpi_card(kc1, kpi["total_scans"],       "Total Scans")
        _kpi_card(kc2, kpi["critical_alerts"],   "Critical / High Alerts")
        _kpi_card(kc3, kpi["prompt_injections"], "Injection Attempts Blocked")
        _kpi_card(kc4, kpi["open_cases"],        "Open Cases")
        _kpi_card(kc5, kpi["resolved_cases"],    "Resolved Cases")

        chain_ok = kpi.get("audit_chain_ok", True)
        chain_html = (
            '<span style="color:#27AE60; font-weight:700;">✅ Intact</span>'
            if chain_ok else
            '<span style="color:#C0392B; font-weight:700;">❌ TAMPERED</span>'
        )
        st.markdown(f"**🔗 Audit Chain:** {chain_html}", unsafe_allow_html=True)

        st.markdown("---")

        # ── Admin sub-tabs ────────────────────────────────────────────────
        a_tab1, a_tab2, a_tab3 = st.tabs([
            "📋 Incident Management",
            "📈 ML Benchmark Dashboard",
            "🔗 Audit Log Viewer",
        ])

        with a_tab1:
            incidents = get_all_incidents(limit=100)
            if not incidents:
                st.info("No incidents recorded yet. Run a scan from the Fraud Scanner tab.")
            else:
                df = pd.DataFrame(incidents)
                display_cols = ["case_ref", "timestamp", "risk_level", "risk_score",
                                "scam_type", "url_risk_score", "prompt_injection_flag",
                                "status", "language"]
                df_display = df[[c for c in display_cols if c in df.columns]].copy()
                df_display["timestamp"] = df_display["timestamp"].str[:19].str.replace("T", " ")
                df_display["risk_score"] = df_display["risk_score"].round(1)
                df_display["url_risk_score"] = df_display["url_risk_score"].round(1)
                df_display["prompt_injection_flag"] = df_display["prompt_injection_flag"].map(
                    {0: "No", 1: "⚠️ YES"}
                )

                st.dataframe(
                    df_display,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "risk_level": st.column_config.TextColumn("Risk Level"),
                        "risk_score": st.column_config.ProgressColumn(
                            "Risk Score", min_value=0, max_value=100, format="%.1f"
                        ),
                    },
                )
                st.caption(f"Showing {len(incidents)} most recent incidents.")

                st.markdown("#### 🔄 Update Case Status")
                with st.form("status_update_form"):
                    sel_ref = st.selectbox(
                        "Select Case Reference",
                        [i["case_ref"] for i in incidents],
                    )
                    new_status = st.selectbox(
                        "New Status",
                        ["Open", "Under Review", "Escalated", "Resolved"],
                    )
                    rev_notes = st.text_area("Reviewer Notes", height=80, max_chars=500)
                    update_btn = st.form_submit_button("✅ Update Status", type="primary")

                if update_btn:
                    success = update_incident_status(
                        case_ref=sel_ref,
                        new_status=new_status,
                        reviewer_notes=sanitize_input(rev_notes, max_len=500),
                        actor_role=admin_user_info.get("role", "admin"),
                    )
                    if success:
                        st.success(f"✅ Case **{sel_ref}** updated to **{new_status}**.")
                        st.rerun()
                    else:
                        st.error("Update failed. Check the case reference.")

        with a_tab2:
            metrics_path = BASE_DIR / "ml" / "metrics.json"
            comp_chart   = BASE_DIR / "ml" / "model_comparison.png"
            cm_chart     = BASE_DIR / "ml" / "confusion_matrix.png"

            if not metrics_path.exists():
                st.warning(
                    "⚠️ ML artifacts not found. "
                    "Run `python ml/train_model.py` to generate them."
                )
                if st.button("🚀 Train Models Now", type="primary"):
                    with st.spinner("Training 6 models with leak-free 5x5 CV…"):
                        import subprocess
                        result_train = subprocess.run(
                            [sys.executable, str(BASE_DIR / "ml" / "train_model.py")],
                            capture_output=True, text=True, cwd=str(BASE_DIR)
                        )
                        if result_train.returncode == 0:
                            st.success("✅ Training complete!")
                            st.rerun()
                        else:
                            st.error(f"Training failed:\n{result_train.stderr[:800]}")
            else:
                with open(str(metrics_path), "r", encoding="utf-8") as f:
                    metrics_data = json.load(f)

                best_model = metrics_data.get("best_model", "N/A")
                st.markdown(f"**Best Model:** `{best_model}` | "
                            f"**Train samples:** {metrics_data.get('train_size', 'N/A')} | "
                            f"**Test samples:** {metrics_data.get('test_size', 'N/A')} | "
                            f"**Features:** {metrics_data.get('feature_count', 'N/A')}")

                models_data = metrics_data.get("models", {})
                if models_data:
                    metric_rows = []
                    for mname, mvals in models_data.items():
                        metric_rows.append({
                            "Model": mname,
                            "Accuracy":    mvals.get("accuracy", 0),
                            "Precision":   mvals.get("precision", 0),
                            "Recall":      mvals.get("recall", 0),
                            "F1-Score":    mvals.get("f1_score", 0),
                            "ROC-AUC":     mvals.get("roc_auc", 0),
                            "CV F1 (mean)": mvals.get("cv_f1_mean", 0),
                            "CV AUC (mean)": mvals.get("cv_auc_mean", 0),
                        })
                    df_metrics = pd.DataFrame(metric_rows).set_index("Model")
                    st.dataframe(
                        df_metrics.style.format("{:.4f}").highlight_max(
                            axis=0, color="#D5F5E3"
                        ),
                        use_container_width=True,
                    )

                img_col1, img_col2 = st.columns(2)
                with img_col1:
                    if comp_chart.exists():
                        st.image(str(comp_chart), caption="Model Comparison Chart", use_container_width=True)
                    else:
                        st.info("model_comparison.png not found.")
                with img_col2:
                    if cm_chart.exists():
                        st.image(str(cm_chart), caption="Best Model Confusion Matrix", use_container_width=True)
                    else:
                        st.info("confusion_matrix.png not found.")

        with a_tab3:
            st.markdown("#### 🔗 HMAC-SHA256 Hash-Chained Audit Log")

            if st.button("🔐 Verify Audit Chain Integrity", type="primary"):
                is_valid, fail_id, msg = verify_audit_chain()
                if is_valid:
                    st.markdown(
                        f'<div class="success-card"><strong>{html.escape(str(msg))}</strong></div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="danger-card">❌ <strong>CHAIN INTEGRITY FAILURE</strong><br>{html.escape(str(msg))}</div>',
                        unsafe_allow_html=True
                    )

            audit_rows = get_audit_logs(limit=200)
            if audit_rows:
                df_audit = pd.DataFrame(audit_rows)
                df_audit["timestamp"] = df_audit["timestamp"].str[:19].str.replace("T", " ")
                df_audit["prev_hash"] = df_audit["prev_hash"].str[:12] + "…"
                df_audit["current_hash"] = df_audit["current_hash"].str[:12] + "…"
                show_cols = ["id", "timestamp", "actor_role", "action",
                             "case_ref", "details", "prev_hash", "current_hash"]
                st.dataframe(
                    df_audit[[c for c in show_cols if c in df_audit.columns]],
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(f"Showing {len(audit_rows)} most recent audit entries.")
            else:
                st.info("No audit log entries yet.")

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; font-size:0.82rem; padding:10px 0;">
  <strong>FraudResponse Desk</strong> — Built for Pakistan |
  Team: Bhavita Bhanani, Muhammad Sufyan, Sheeza Waqar, Ahmed Mujtaba, Muhammad Mubashar |
  Security-by-Design · Zero PII to Cloud · 100% Free Stack<br>
  ⚠️ <em>For educational and personal protection use. Not a substitute for official law enforcement reporting.</em>
</div>
""", unsafe_allow_html=True)