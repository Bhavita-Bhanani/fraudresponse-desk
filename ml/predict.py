"""
ml/predict.py
Real-time inference engine for FraudResponse Desk.
Returns: predicted label, calibrated probability, top risk drivers, extracted URLs.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import joblib
from scipy.sparse import hstack, csr_matrix

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
ML_DIR = BASE_DIR / "ml"

BEST_MODEL_PATH = ML_DIR / "best_model.pkl"
VECTORIZER_PATH = ML_DIR / "vectorizer.pkl"
METRICS_PATH = ML_DIR / "metrics.json"

sys.path.insert(0, str(BASE_DIR))
from ml.preprocess import full_preprocess, extract_urls, extract_numeric_features

# ---------------------------------------------------------------------------
# Lazy model loader (cached after first load)
# ---------------------------------------------------------------------------
_model_cache: Dict[str, Any] = {}


def _load_artifacts() -> Optional[Dict[str, Any]]:
    """Load model and vectorizer, caching after first call."""
    global _model_cache
    if "model" in _model_cache:
        return _model_cache

    if not BEST_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        logger.warning("ML artifacts not found. Run ml/train_model.py first.")
        return None

    try:
        model = joblib.load(str(BEST_MODEL_PATH))
        vectorizer = joblib.load(str(VECTORIZER_PATH))
        _model_cache = {"model": model, "vectorizer": vectorizer}

        # Load model name from metrics
        if METRICS_PATH.exists():
            with open(str(METRICS_PATH), "r", encoding="utf-8") as f:
                metrics = json.load(f)
            _model_cache["model_name"] = metrics.get("best_model", "Unknown")
        return _model_cache
    except Exception as e:
        logger.error(f"Failed to load ML artifacts: {e}")
        return None


def _get_top_tfidf_features(vectorizer, tfidf_row, top_n: int = 8) -> List[str]:
    """Extract top contributing TF-IDF feature names from a sparse row."""
    try:
        feature_names = vectorizer.get_feature_names_out()
        row_array = np.asarray(tfidf_row.todense()).flatten()
        # Get indices sorted by weight descending
        top_indices = row_array.argsort()[::-1][:top_n]
        return [str(feature_names[i]) for i in top_indices if row_array[i] > 0]
    except Exception:
        return []


def _describe_risk_drivers(numeric_feats: Dict[str, float], tfidf_features: List[str]) -> List[str]:
    """Compose human-readable risk driver descriptions."""
    drivers = []

    if numeric_feats.get("otp_pin_flag", 0):
        drivers.append("🔑 OTP/PIN sharing request detected")
    if numeric_feats.get("url_count", 0) > 0:
        cnt = int(numeric_feats["url_count"])
        drivers.append(f"🔗 {cnt} URL(s) found in message")
    if numeric_feats.get("suspicious_tld_flag", 0):
        drivers.append("⚠️ Suspicious domain TLD (.xyz/.top/.click/.tk)")
    if numeric_feats.get("url_shortener_flag", 0):
        drivers.append("🔀 URL shortener detected (bit.ly / tinyurl)")
    if numeric_feats.get("urgency_score", 0) >= 2:
        drivers.append(f"🚨 High urgency language ({int(numeric_feats['urgency_score'])} indicators)")
    elif numeric_feats.get("urgency_score", 0) == 1:
        drivers.append("⏰ Urgency language detected")
    if numeric_feats.get("financial_kw_count", 0) >= 2:
        drivers.append(f"💳 {int(numeric_feats['financial_kw_count'])} financial credential keywords")
    if numeric_feats.get("digit_density", 0) > 0.12:
        drivers.append("🔢 Unusually high digit density (OTP/CNIC pattern)")
    if numeric_feats.get("uppercase_ratio", 0) > 0.3:
        drivers.append("📢 Excessive uppercase usage (alarm tactic)")

    # Top TF-IDF features (lexical evidence)
    if tfidf_features:
        top_shown = tfidf_features[:5]
        drivers.append(f"📝 Key terms: {', '.join(top_shown)}")

    return drivers if drivers else ["ℹ️ No strong phishing signals detected"]


def predict(raw_text: str) -> Dict[str, Any]:
    """
    Run real-time fraud inference on raw input text.

    Returns dict with:
        is_scam (bool), probability (0-100 float), label (int),
        risk_level (str), model_name (str), risk_drivers (list[str]),
        extracted_urls (list[str]), numeric_features (dict),
        ml_available (bool), error (str|None)
    """
    result_base = {
        "is_scam": False,
        "probability": 0.0,
        "label": 0,
        "risk_level": "LOW",
        "model_name": "Rule-Based Fallback",
        "risk_drivers": [],
        "extracted_urls": [],
        "numeric_features": {},
        "ml_available": False,
        "error": None,
    }

    if not raw_text or not raw_text.strip():
        result_base["error"] = "Empty input"
        return result_base

    # Always extract URLs and numeric features (rule-based, no model needed)
    cleaned_text, numeric_feats = full_preprocess(raw_text)
    urls = extract_urls(raw_text)
    result_base["extracted_urls"] = urls
    result_base["numeric_features"] = numeric_feats

    # Try loading ML model
    artifacts = _load_artifacts()

    if artifacts is None:
        # Fallback: rule-based score only
        rule_score = _rule_based_score(numeric_feats)
        result_base["probability"] = rule_score
        result_base["is_scam"] = rule_score >= 50.0
        result_base["label"] = 1 if rule_score >= 50.0 else 0
        result_base["risk_level"] = _score_to_level(rule_score)
        result_base["risk_drivers"] = _describe_risk_drivers(numeric_feats, [])
        result_base["model_name"] = "Rule-Based Fallback (no model trained)"
        return result_base

    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]
    model_name = artifacts.get("model_name", "Best Model")

    try:
        # Build feature vector
        tfidf_row = vectorizer.transform([cleaned_text])
        num_row = csr_matrix(
            np.array([[numeric_feats[k] for k in sorted(numeric_feats.keys())]], dtype=np.float32)
        )
        # Align numeric feature order with training (sorted keys)
        num_values = [
            numeric_feats.get("digit_density", 0),
            numeric_feats.get("financial_kw_count", 0),
            numeric_feats.get("otp_pin_flag", 0),
            numeric_feats.get("suspicious_tld_flag", 0),
            numeric_feats.get("symbol_ratio", 0),
            numeric_feats.get("text_length", 0),
            numeric_feats.get("uppercase_ratio", 0),
            numeric_feats.get("urgency_score", 0),
            numeric_feats.get("url_count", 0),
            numeric_feats.get("url_shortener_flag", 0),
        ]
        num_row = csr_matrix(np.array([num_values], dtype=np.float32))
        X_combined = hstack([tfidf_row, num_row])

        # Predict
        label = int(model.predict(X_combined)[0])

        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_combined)[0][1]) * 100.0
        else:
            proba = 100.0 if label == 1 else 5.0

        # Calibrate: blend ML prob with rule-based signal
        rule_score = _rule_based_score(numeric_feats)
        calibrated_proba = round(0.70 * proba + 0.30 * rule_score, 2)
        calibrated_proba = min(max(calibrated_proba, 0.0), 100.0)

        # If rule score is very high, floor calibrated at 60
        if rule_score >= 70 and calibrated_proba < 60:
            calibrated_proba = max(calibrated_proba, 60.0)

        tfidf_features = _get_top_tfidf_features(vectorizer, tfidf_row)
        risk_drivers = _describe_risk_drivers(numeric_feats, tfidf_features)

        return {
            "is_scam": calibrated_proba >= 50.0,
            "probability": calibrated_proba,
            "label": label,
            "risk_level": _score_to_level(calibrated_proba),
            "model_name": model_name,
            "risk_drivers": risk_drivers,
            "extracted_urls": urls,
            "numeric_features": numeric_feats,
            "ml_available": True,
            "error": None,
        }

    except Exception as e:
        logger.error(f"ML prediction failed: {e}")
        rule_score = _rule_based_score(numeric_feats)
        result_base.update({
            "probability": rule_score,
            "is_scam": rule_score >= 50.0,
            "label": 1 if rule_score >= 50.0 else 0,
            "risk_level": _score_to_level(rule_score),
            "risk_drivers": _describe_risk_drivers(numeric_feats, []),
            "model_name": "Rule-Based Fallback (inference error)",
            "ml_available": False,
            "error": str(e),
        })
        return result_base


def _rule_based_score(feats: Dict[str, float]) -> float:
    """
    Deterministic rule-based phishing score (0-100).
    Used as fallback when ML model is unavailable.
    """
    score = 0.0

    score += feats.get("otp_pin_flag", 0) * 30.0
    score += feats.get("suspicious_tld_flag", 0) * 25.0
    score += feats.get("url_shortener_flag", 0) * 15.0
    score += min(feats.get("url_count", 0) * 8.0, 20.0)
    score += min(feats.get("urgency_score", 0) * 6.0, 25.0)
    score += min(feats.get("financial_kw_count", 0) * 5.0, 20.0)
    score += feats.get("digit_density", 0) * 40.0  # max ~0.3 → 12 pts
    score += feats.get("uppercase_ratio", 0) * 15.0

    return round(min(score, 100.0), 2)


def _score_to_level(score: float) -> str:
    """Convert numeric risk score to categorical risk level."""
    if score >= 80:
        return "CRITICAL"
    elif score >= 60:
        return "HIGH"
    elif score >= 35:
        return "MEDIUM"
    else:
        return "LOW"
