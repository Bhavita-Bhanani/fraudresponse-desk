# Product Requirements Document
## FraudResponse Desk — Pakistan Digital Fraud Prevention Platform

**Version:** 1.0.0  
**Date:** December 2026  
**Team:** Bhavita Bhanani, Muhammad Sufyan, Sheeza Waqar, Ahmed Mujtaba, Muhammad Mubashar 
**Hackathon:** Aspire PakAngels

---

## 1. Problem Statement

Pakistan's digital payments ecosystem (JazzCash, Easypaisa, HBL, UBL, Meezan) has
grown to 90M+ mobile wallet users, creating a large attack surface for SMS/WhatsApp fraud.

**Key pain points:**
- Victims lose on average PKR 15,000–50,000 per fraud incident
- 72% of victims do not know the correct escalation pathway
- No bilingual (Urdu/English) fraud detection tool exists for general consumers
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
| Rural/low-literacy users | BISP beneficiaries, rural populations | Urdu-language interface, simple UI |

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
| Frontend | Streamlit (Community Cloud) | Free | Rapid UI, Python-native, mobile-responsive |
| ML Models | scikit-learn, XGBoost, LightGBM | Free | State-of-art classifiers, no GPU needed |
| LLM Reasoning | Groq API (free tier) | Free | 100 req/day free, llama-3.3-70b |
| LLM Fallback | Rule-based Python engine | Free | Always works offline/keyless |
| Database | SQLite | Free | Zero-setup, file-based, Streamlit Cloud compatible |
| URL Analysis | Local Python (zero API) | Free | Deterministic, no latency, no cost |
| Browser Extension | Manifest V3 JS | Free | Chrome/Edge, no backend dependency |
| Hosting | Streamlit Community Cloud | Free | GitHub push-to-deploy |
| Auth | PBKDF2-HMAC-SHA256 (stdlib) | Free | No auth service dependency |

**Total infrastructure cost: $0.00/month**

---

## 4. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERFACES                          │
│  Streamlit Web App (app.py)  │  Chrome/Edge Extension      │
│  - Fraud Scanner             │  - Local phishing detection │
│  - Panic Mode Wizard         │  - Zero-latency scoring     │
│  - Case Tracker              │  - Escalate to web app      │
│  - Admin Portal (RBAC)       │                             │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│               AGENTIC PIPELINE (agent_pipeline.py)          │
│                                                             │
│  Step 1: Sanitize & Security Gate                           │
│    ├── sanitize_input() — XSS/SQLi/control chars           │
│    ├── detect_prompt_injection() — LLM hijack guard        │
│    └── RateLimiter — 20 req/min per session                │
│                                                             │
│  Step 2: Dual Detection                                     │
│    ├── ML Classifier (best_model.pkl)                      │
│    └── URL Analyzer (deterministic, local)                 │
│    → Hybrid Risk Score (ML 55% + URL 30% + urgency 10%)   │
│                                                             │
│  Step 3: PII Redaction Gate ← BEFORE any LLM call         │
│    └── mask_pii() — CNIC/mobile/IBAN/OTP/email            │
│                                                             │
│  Step 4: AI Action Planner                                  │
│    ├── Groq LLM (if key configured) — JSON-structured      │
│    └── Rule-Based Fallback — Pakistan-specific rules       │
│                                                             │
│  Step 5: Evidence Packet Generator                          │
│    └── SHA-256 signed, downloadable .txt                  │
│                                                             │
│  Step 6: Audit Log                                          │
│    └── SHA-256 hash-chained, tamper-evident                │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│                   DATA LAYER                                │
│  SQLite (fraudresponse.db)                                  │
│    ├── incidents — scan records, evidence packets          │
│    ├── audit_logs — hash-chained tamper-evident log        │
│    └── users — PBKDF2-hashed credentials, RBAC roles      │
│                                                             │
│  ML Artifacts (ml/)                                         │
│    ├── best_model.pkl — LightGBM/XGBoost/LR/RF (best)     │
│    ├── vectorizer.pkl — TF-IDF (1,2)-gram, 5000 features  │
│    └── metrics.json — benchmark results                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. ML Model Design

### Feature Engineering
- **TF-IDF** (unigrams + bigrams, sublinear TF, 5000 features) on cleaned multilingual text
- **10 Numeric features**: URL count, suspicious TLD flag, urgency score, OTP/PIN keyword
  flag, digit density, uppercase ratio, symbol ratio, financial keyword count,
  URL shortener flag, text length

### Models Trained
| Model | Key Hyperparameters |
|-------|---------------------|
| Logistic Regression | C=1.0, class_weight=balanced |
| Random Forest | n_estimators=200, max_depth=10, balanced |
| XGBoost | n_estimators=200, max_depth=6, lr=0.1 |
| LightGBM | n_estimators=200, max_depth=6, lr=0.1, balanced |

### Evaluation
- Stratified 80/20 train/test split
- 5-fold cross-validation F1
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
- Best model selected by F1-score, saved as `best_model.pkl`

---

## 6. Security-by-Design Principles

| Control | Implementation |
|---------|---------------|
| No hardcoded secrets | API keys via `st.secrets` or `.env` only |
| PII protection | `mask_pii()` runs before ANY LLM/storage call |
| Prompt injection guard | Pattern-based detection on every input |
| XSS prevention | `sanitize_input()` escapes HTML entities |
| SQLi prevention | 100% parameterized queries in `database.py` |
| Password security | PBKDF2-HMAC-SHA256, 260,000 iterations, random salt |
| Rate limiting | 20 requests/60s per session, sliding window |
| Audit integrity | SHA-256 hash-chained audit log, tamper detection |
| Minimal data | Only masked text stored; raw PII never persisted |
| `.gitignore` | Blocks `.env`, `secrets.toml`, `*.db`, `__pycache__` |

---

## 7. Scam Type Coverage

| Scam Type | Description | Pakistan Context |
|-----------|-------------|-----------------|
| `otp_phishing` | OTP/PIN sharing via fake bank/wallet SMS | Most common, all telcos |
| `wallet_block` | Fake JazzCash/Easypaisa suspension threat | 40M+ wallet users targeted |
| `bisp_spoof` | Fake BISP/Ehsaas government payment lure | Targets vulnerable populations |
| `utility_disconnection` | Fake WAPDA/K-Electric/SNGPL disconnect | Seasonal surge in winter |
| `job_delivery_scam` | Fake job offers, customs fees | Youth unemployment exploitation |
| `sim_swap` | SIM hijacking via social engineering | Telco impersonation |

---

## 8. Phase 2 Roadmap — Offline SMS Screening

**Goal:** Screen incoming SMS on-device without internet for rural Pakistan.

| Feature | Approach | Timeline |
|---------|----------|----------|
| Offline ML model | TFLite conversion of LightGBM | Q1 2027 |
| Android SMS hook | Background service, FCM | Q1 2027 |
| iOS shortcut | Shortcuts app integration | Q2 2027 |
| Local Urdu NLP | Quantized multilingual model | Q2 2027 |
| SMS gateway integration | Telco API partnerships | Q3 2027 |
| Batch BISP SMS verification | 8171 official API integration | Q3 2027 |

---

## 9. Success Metrics

| KPI | Target (6 months post-launch) |
|-----|-------------------------------|
| Monthly active users | 10,000+ |
| Fraud cases flagged | 5,000+/month |
| Evidence packets generated | 2,000+/month |
| FIA referrals via platform | 500+/month |
| ML model F1-score | ≥ 0.90 |
| Average time-to-evidence | < 30 seconds |

---

*FraudResponse Desk — Built for Pakistan 🇵🇰 | Aspire PakAngels Hackathon 2026*
