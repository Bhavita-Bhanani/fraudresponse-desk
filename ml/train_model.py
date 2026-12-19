"""
ml/train_model.py
Trains 4 models (Logistic Regression, Random Forest, XGBoost, LightGBM)
on the Pakistan fraud dataset, benchmarks all, saves the best model,
vectorizer, metrics JSON, and comparison charts.

Run: python ml/train_model.py
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pathlib import Path
from typing import Dict, Any, Tuple

# scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

# XGBoost / LightGBM
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import joblib

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / "data" / "fraud_dataset.csv"
ML_DIR = BASE_DIR / "ml"

BEST_MODEL_PATH = ML_DIR / "best_model.pkl"
VECTORIZER_PATH = ML_DIR / "vectorizer.pkl"
METRICS_PATH = ML_DIR / "metrics.json"
COMPARISON_CHART_PATH = ML_DIR / "model_comparison.png"
CONFUSION_MATRIX_PATH = ML_DIR / "confusion_matrix.png"

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(BASE_DIR))
from ml.preprocess import full_preprocess, preprocess_for_tfidf


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # Drop rows with missing text or label
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    print(f"[DATA] Loaded {len(df)} rows | Scam: {df['label'].sum()} | Legit: {(df['label']==0).sum()}")
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> Tuple[Any, np.ndarray, TfidfVectorizer]:
    """
    Build combined feature matrix:
      - TF-IDF on cleaned text (unigrams + bigrams, sublinear TF)
      - 10 numeric phishing-signal features
    Returns (X_combined_sparse, y, fitted_tfidf_vectorizer)
    """
    cleaned_texts = []
    numeric_rows = []

    for _, row in df.iterrows():
        cleaned, num_feats = full_preprocess(str(row["text"]))
        cleaned_texts.append(cleaned)
        numeric_rows.append(list(num_feats.values()))

    # TF-IDF vectorizer
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=5000,
        min_df=1,
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
    )
    X_tfidf = tfidf.fit_transform(cleaned_texts)

    # Numeric features as sparse
    X_numeric = csr_matrix(np.array(numeric_rows, dtype=np.float32))

    # Combine
    X_combined = hstack([X_tfidf, X_numeric])
    y = df["label"].values

    print(f"[FEATURES] TF-IDF shape: {X_tfidf.shape} | Numeric: {X_numeric.shape} | Combined: {X_combined.shape}")
    return X_combined, y, tfidf


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
def get_models() -> Dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="logloss",
            scale_pos_weight=1.0, random_state=42,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            class_weight="balanced", random_state=42,
            verbose=-1,
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, X_train, X_test, y_train, y_test, name: str) -> Dict[str, float]:
    """Train and evaluate a single model, return metrics dict."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = y_pred.astype(float)

    # Cross-validation F1 on training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)

    metrics = {
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score":  round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_test, y_proba)), 4),
        "cv_f1_mean": round(float(cv_f1.mean()), 4),
        "cv_f1_std":  round(float(cv_f1.std()), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    print(f"\n[{name}]")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k:20s}: {v}")

    return metrics


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_model_comparison(all_metrics: Dict[str, Dict]) -> None:
    """Save a grouped bar chart comparing all 4 models across 5 metrics."""
    model_names = list(all_metrics.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    x = np.arange(len(metric_keys))
    width = 0.18
    colors = ["#C0392B", "#2980B9", "#27AE60", "#F39C12"]

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor("#F4F6F8")
    ax.set_facecolor("#FFFFFF")

    for i, (name, color) in enumerate(zip(model_names, colors)):
        vals = [all_metrics[name].get(mk, 0) for mk in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=name, color=color, alpha=0.88, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7.5, color="#1A1A2E",
            )

    ax.set_xlabel("Metric", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("FraudResponse Desk – ML Model Benchmark", fontsize=14, fontweight="bold", color="#1A1A2E")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(str(COMPARISON_CHART_PATH), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[CHART] Model comparison saved → {COMPARISON_CHART_PATH}")


def plot_confusion_matrix(model, X_test, y_test, model_name: str) -> None:
    """Save confusion matrix heatmap for the best model."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#F4F6F8")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legit (0)", "Scam (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Reds")
    ax.set_title(
        f"Confusion Matrix – {model_name}\nFraudResponse Desk",
        fontsize=12, fontweight="bold", color="#1A1A2E"
    )
    plt.tight_layout()
    plt.savefig(str(CONFUSION_MATRIX_PATH), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[CHART] Confusion matrix saved → {CONFUSION_MATRIX_PATH}")


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def train_and_save() -> None:
    print("=" * 60)
    print("FraudResponse Desk – ML Training Pipeline")
    print("=" * 60)

    # 1. Load data
    df = load_data()

    # 2. Build features
    X, y, tfidf = build_features(df)

    # 3. Stratified train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"\n[SPLIT] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # 4. Train and evaluate all models
    models = get_models()
    all_metrics: Dict[str, Dict] = {}
    trained_models: Dict[str, Any] = {}

    for name, model in models.items():
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        all_metrics[name] = metrics
        trained_models[name] = model

    # 5. Select best model by F1-score
    best_name = max(all_metrics, key=lambda n: all_metrics[n]["f1_score"])
    best_model = trained_models[best_name]
    best_metrics = all_metrics[best_name]

    print(f"\n[BEST MODEL] {best_name} → F1={best_metrics['f1_score']:.4f} | ROC-AUC={best_metrics['roc_auc']:.4f}")

    # 6. Save artifacts
    joblib.dump(best_model, str(BEST_MODEL_PATH))
    print(f"[SAVE] Best model → {BEST_MODEL_PATH}")

    joblib.dump(tfidf, str(VECTORIZER_PATH))
    print(f"[SAVE] Vectorizer  → {VECTORIZER_PATH}")

    # Save metrics JSON (convert numpy types)
    output_metrics = {
        "best_model": best_name,
        "models": all_metrics,
        "feature_count": X.shape[1],
        "train_size": int(X_train.shape[0]),
        "test_size":  int(X_test.shape[0]),
    }
    with open(str(METRICS_PATH), "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, indent=2, default=str)
    print(f"[SAVE] Metrics     → {METRICS_PATH}")

    # 7. Generate charts
    plot_model_comparison(all_metrics)
    plot_confusion_matrix(best_model, X_test, y_test, best_name)

    print("\n" + "=" * 60)
    print("Training complete. All artifacts saved to ml/")
    print("=" * 60)


if __name__ == "__main__":
    train_and_save()
