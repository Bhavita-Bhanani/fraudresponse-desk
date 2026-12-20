# Product Requirements Document
## FraudResponse Desk — Pakistan Digital Fraud Prevention Platform

**Version:** 1.1.0  
**Date:** December 2026  
**Team:** Bhavita Bhanani, Muhammad Sufyan, Sheeza Waqar, Ahmed Mujtaba, Muhammad Mubashar  
**Hackathon:** Aspire PakAngels

---

## 1. Problem Statement

Pakistan's digital payments ecosystem (JazzCash, Easypaisa, HBL, UBL, Meezan) has grown to 90M+ mobile wallet users, creating a large attack surface for SMS/WhatsApp fraud.

**Key pain points:**
- Victims lose on average PKR 15,000–50,000 per fraud incident
- 72% of victims do not know the correct escalation pathway
- No multilingual (English / Urdu RTL / Roman Urdu) fraud detection tool exists for general consumers
- Evidence is scattered — victims cannot generate a structured complaint packet
- First 30 minutes are critical for fund recovery, yet victims waste time searching for helplines

**Scale of problem:**
- PTA received 2.3M+ cybercrime complaints in 2023
- FIA Cybercrime Wing reports 40%+ increase YoY in mobile wallet fraud
- BISP/Ehsaas spoofing affects Pakistan's most vulnerable populations

---

## 2. Users

### B2C (Primary)
| Segment | Description | Need |
|---------|-------------|------|
| General public | Mobile wallet users, SMS recipients | Instant fraud detection, evidence generation |
| Fraud victims | People who just experienced fraud | Panic mode, immediate escalation guidance |
| Rural/low-literacy users | BISP beneficiaries, rural populations | Urdu (RTL) interface, simple UI |

### B2B2C (Secondary)
| Segment | Description | Need |
|---------|-------------|------|
| Banks / Fintechs | HBL, UBL, JazzCash, Easypaisa | Embeddable fraud API, bulk SMS screening |
| NGOs / CSOs | Digital literacy programs | Awareness tool, training resource |
| Law enforcement | FIA Cybercrime Wing, PTA | Structured evidence packets, audit trails |
| Corporate IT | Enterprise phishing defense | Browser extension deployment |

---

## 3. Zero-Cost Technology Stack

| Layer | Technology | Cost | Justification |
|-------|-----------|------|---------------|
| Frontend | Streamlit (Community Cloud) | Free | Rapid UI, Python-native, mobile-responsive, Urdu RTL support |
| Visualization | Plotly | Free | Interactive risk gauges and ML benchmark dashboards |
| OCR | Tesseract OCR | Free | Extracts text from scam screenshots locally |
| ML Models | scikit-learn, XGBoost, LightGBM | Free | State-of-art classifiers, no GPU needed |
| LLM Reasoning | Groq API (free tier) | Free | 100 req/day free, llama-3.3-70b |
| LLM Fallback | Rule-based Python engine | Free | Always works offline/keyless |
| Database | SQLite | Free | Zero-setup, file-based, Streamlit Cloud compatible |
| URL Analysis | Local Python (zero API) | Free | Deterministic, no latency, no cost |
| Browser Extension | Manifest V3 JS | Free | Chrome/Edge, no backend dependency |
| Hosting | Streamlit Community Cloud | Free | GitHub push-to-deploy |
| Auth & Alerts | PBKDF2-HMAC-SHA256 (stdlib) + SMTP | Free | No external auth service dependency |

**Total infrastructure cost: $0.00/month**

---

## 4. Architecture
