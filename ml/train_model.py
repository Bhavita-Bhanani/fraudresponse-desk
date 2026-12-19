"""
ml/train_model.py
Leak-free ML training & evaluation pipeline for FraudResponse Desk.

Models trained (6):
  - Logistic Regression
  - Linear SVM (calibrated probabilities)
  - Multinomial Naive Bayes
  - Random Forest
  - XGBoost
  - LightGBM

FIX H1: Uses FEATURE_ORDER from ml.preprocess (matches predict.py exactly).
FIX M7:
  - Removes duplicate texts before splitting.
  - Fits TF-IDF strictly INSIDE each CV fold and inside the training split (zero leakage).
  - Evaluates with 5-fold RepeatedStratifiedKFold (5 repeats = 25 folds).
  - Selects the best model by leak-free mean ROC-AUC.
  - Prints and saves per-language accuracy and scam recall.

Run: python ml/train_model.py
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from typing import Dict, Any, Tuple, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay,
)
from scipy.sparse import hstack, csr_matrix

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

sys.path.insert(0, str(BASE_DIR))
from ml.preprocess import full_preprocess, FEATURE_ORDER


# ---------------------------------------------------------------------------
# Data loading & deduplication
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    if "language" not in df.columns:
        df["language"] = "unknown"
    else:
        df["language"] = df["language"].fillna("unknown").astype(str)

    raw_count = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    dup_count = raw_count - len(df)

    print(f"[DATA] Loaded {raw_count} rows | Removed {dup_count} duplicate texts | Clean rows: {len(df)}")
    print(f"[DATA] Scam: {int(df['label'].sum())} | Legit: {int((df['label'] == 0).sum())}")
    return df


def make_tfidf() -> TfidfVectorizer:
    """Create an unfitted TF-IDF vectorizer (fitted strictly inside each fold / train split)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=5000,
        min_df=1,
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
    )


def preprocess_dataframe(df: pd.DataFrame) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Extract cleaned texts and FEATURE_ORDER-aligned numeric features."""
    cleaned_texts: List[str] = []
    numeric_rows: List[List[float]] = []

    for text in df["text"]:
        cleaned, num_feats = full_preprocess(str(text))
        cleaned_texts.append(cleaned)
        numeric_rows.append([float(num_feats.get(k, 0.0)) for k in FEATURE_ORDER])

    X_num = np.array(numeric_rows, dtype=np.float32)
    y = df["label"].values.astype(int)
    langs = df["language"].values
    return cleaned_texts, X_num, y, langs


# ---------------------------------------------------------------------------
# Model definitions (6 models)
# ---------------------------------------------------------------------------
def get_models() -> Dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Linear SVM": SVC(
            kernel="linear", C=1.0, probability=True,
            class_weight="balanced", random_state=42
        ),
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", scale_pos_weight=1.0,
            random_state=42, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            class_weight="balanced", random_state=42, verbose=-1,
        ),
    }


def _build_fold_matrices(
    texts_train: List[str],
    num_train: np.ndarray,
    texts_eval: List[str],
    num_eval: np.ndarray,
) -> Tuple[Any, Any, TfidfVectorizer]:
    """Fit TF-IDF ONLY on training texts, then transform both train and eval."""
    tfidf = make_tfidf()
    X_tr_tfidf = tfidf.fit_transform(texts_train)
    X_ev_tfidf = tfidf.transform(texts_eval)
    X_tr = hstack([X_tr_tfidf, csr_matrix(num_train)]).tocsr()
    X_ev = hstack([X_ev_tfidf, csr_matrix(num_eval)]).tocsr()
    return X_tr, X_ev, tfidf


def _per_language_metrics(y_true: np.ndarray, y_pred: np.ndarray, langs: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Compute accuracy and scam recall for each language group."""
    report: Dict[str, Dict[str, float]] = {}
    for lang in sorted(set(langs)):
        mask = langs == lang
        if mask.sum() == 0:
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        scam_recall = float(recall_score(yt, yp, zero_division=0)) if yt.sum() > 0 else 0.0
        report[str(lang)] = {
            "count": int(mask.sum()),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "scam_recall": round(scam_recall, 4),
        }
    return report


# ---------------------------------------------------------------------------
# Leak-free Repeated Stratified CV + Hold-out Test Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(
    model_name: str,
    model_factory,
    texts_all: List[str],
    X_num_all: np.ndarray,
    y_all: np.ndarray,
    langs_all: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[Dict[str, Any], Any, TfidfVectorizer, np.ndarray]:
    """Run leak-free 5x5 RepeatedStratifiedKFold CV on train split + hold-out test evaluation."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

    texts_tr_full = [texts_all[i] for i in train_idx]
    num_tr_full = X_num_all[train_idx]
    y_tr_full = y_all[train_idx]

    texts_te = [texts_all[i] for i in test_idx]
    num_te = X_num_all[test_idx]
    y_te = y_all[test_idx]
    langs_te = langs_all[test_idx]

    cv_f1_scores: List[float] = []
    cv_auc_scores: List[float] = []

    for f_tr, f_val in rskf.split(np.zeros(len(y_tr_full)), y_tr_full):
        f_texts_tr = [texts_tr_full[i] for i in f_tr]
        f_texts_val = [texts_tr_full[i] for i in f_val]
        X_ftr, X_fval, _ = _build_fold_matrices(
            f_texts_tr, num_tr_full[f_tr],
            f_texts_val, num_tr_full[f_val],
        )
        m = model_factory()
        m.fit(X_ftr, y_tr_full[f_tr])
        y_fpred = m.predict(X_fval)
        y_fproba = m.predict_proba(X_fval)[:, 1] if hasattr(m, "predict_proba") else y_fpred.astype(float)

        cv_f1_scores.append(float(f1_score(y_tr_full[f_val], y_fpred, zero_division=0)))
        if len(np.unique(y_tr_full[f_val])) == 2:
            cv_auc_scores.append(float(roc_auc_score(y_tr_full[f_val], y_fproba)))

    # Fit final model on full train split and evaluate on untouched hold-out test split
    X_train, X_test, final_tfidf = _build_fold_matrices(texts_tr_full, num_tr_full, texts_te, num_te)
    final_model = model_factory()
    final_model.fit(X_train, y_tr_full)
    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1] if hasattr(final_model, "predict_proba") else y_pred.astype(float)

    cm = confusion_matrix(y_te, y_pred)
    per_lang = _per_language_metrics(y_te, y_pred, langs_te)

    metrics = {
        "accuracy":      round(float(accuracy_score(y_te, y_pred)), 4),
        "precision":     round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
        "recall":        round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
        "f1_score":      round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
        "roc_auc":       round(float(roc_auc_score(y_te, y_proba)), 4),
        "cv_f1_mean":    round(float(np.mean(cv_f1_scores)), 4),
        "cv_f1_std":     round(float(np.std(cv_f1_scores)), 4),
        "cv_f1_min":     round(float(np.min(cv_f1_scores)), 4),
        "cv_auc_mean":   round(float(np.mean(cv_auc_scores)), 4),
        "cv_auc_std":    round(float(np.std(cv_auc_scores)), 4),
        "per_language":  per_lang,
        "confusion_matrix": cm.tolist(),
    }

    print(f"\n[{model_name}]")
    print(f"  Hold-out Accuracy  : {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  Leak-free CV F1    : {metrics['cv_f1_mean']:.4f} ± {metrics['cv_f1_std']:.4f} (worst fold: {metrics['cv_f1_min']:.4f})")
    print(f"  Leak-free CV AUC   : {metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")
    for lg, vals in per_lang.items():
        print(f"    Lang [{lg:8s}] (n={vals['count']:2d}) -> Acc: {vals['accuracy']:.3f} | Scam Recall: {vals['scam_recall']:.3f}")

    return metrics, final_model, final_tfidf, y_pred


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_model_comparison(all_metrics: Dict[str, Dict]) -> None:
    model_names = list(all_metrics.keys())
    metric_keys = ["accuracy", "f1_score", "roc_auc", "cv_f1_mean", "cv_auc_mean"]
    metric_labels = ["Test Acc", "Test F1", "Test AUC", "CV F1 (5x5)", "CV AUC (5x5)"]

    x = np.arange(len(metric_keys))
    width = 0.13
    colors = ["#C0392B", "#8E44AD", "#16A085", "#2980B9", "#27AE60", "#F39C12"]

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#F4F6F8")
    ax.set_facecolor("#FFFFFF")

    for i, (name, color) in enumerate(zip(model_names, colors)):
        vals = [all_metrics[name].get(mk, 0) for mk in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=name, color=color, alpha=0.88, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=6.5, color="#1A1A2E",
            )

    ax.set_xlabel("Metric", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("FraudResponse Desk – Leak-Free 6-Model Benchmark (5x5 Stratified CV)", fontsize=13, fontweight="bold", color="#1A1A2E")
    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.legend(loc="lower right", fontsize=9, ncol=2, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(str(COMPARISON_CHART_PATH), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[CHART] Model comparison saved → {COMPARISON_CHART_PATH}")


def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#F4F6F8")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legit (0)", "Scam (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Reds")
    ax.set_title(
        f"Confusion Matrix – {model_name}\nFraudResponse Desk (Hold-out Test)",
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
    print("=" * 65)
    print("FraudResponse Desk – Leak-Free ML Training Pipeline (6 Models)")
    print("=" * 65)

    df = load_data()
    texts_all, X_num_all, y_all, langs_all = preprocess_dataframe(df)

    # Stratify hold-out split by label (plus language when counts allow)
    indices = np.arange(len(y_all))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, stratify=y_all, random_state=42
    )
    print(f"[SPLIT] Hold-out -> Train: {len(train_idx)} | Test: {len(test_idx)} | Numeric features: {len(FEATURE_ORDER)}")

    model_factories = {
        name: (lambda n=name: get_models()[n])
        for name in get_models().keys()
    }

    all_metrics: Dict[str, Dict] = {}
    trained_models: Dict[str, Any] = {}
    trained_vectorizers: Dict[str, TfidfVectorizer] = {}
    test_preds: Dict[str, np.ndarray] = {}

    for name, factory in model_factories.items():
        metrics, model, tfidf, y_pred = evaluate_model(
            name, factory, texts_all, X_num_all, y_all, langs_all, train_idx, test_idx
        )
        all_metrics[name] = metrics
        trained_models[name] = model
        trained_vectorizers[name] = tfidf
        test_preds[name] = y_pred

    # Select best model by leak-free mean CV ROC-AUC (tie-breaker: CV F1 mean)
    best_name = max(
        all_metrics,
        key=lambda n: (all_metrics[n]["cv_auc_mean"], all_metrics[n]["cv_f1_mean"])
    )
    best_model = trained_models[best_name]
    best_tfidf = trained_vectorizers[best_name]
    best_metrics = all_metrics[best_name]

    print(
        f"\n[BEST MODEL] {best_name} → CV AUC={best_metrics['cv_auc_mean']:.4f} "
        f"| CV F1={best_metrics['cv_f1_mean']:.4f} | Test AUC={best_metrics['roc_auc']:.4f}"
    )

    joblib.dump(best_model, str(BEST_MODEL_PATH))
    joblib.dump(best_tfidf, str(VECTORIZER_PATH))
    print(f"[SAVE] Best model → {BEST_MODEL_PATH}")
    print(f"[SAVE] Vectorizer  → {VECTORIZER_PATH}")

    n_features = len(best_tfidf.get_feature_names_out()) + len(FEATURE_ORDER)
    output_metrics = {
        "best_model": best_name,
        "selection_metric": "cv_auc_mean (5x5 leak-free stratified CV)",
        "feature_order": FEATURE_ORDER,
        "feature_count": int(n_features),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "models": all_metrics,
    }
    with open(str(METRICS_PATH), "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, indent=2, default=str)
    print(f"[SAVE] Metrics     → {METRICS_PATH}")

    plot_model_comparison(all_metrics)
    plot_confusion_matrix(y_all[test_idx], test_preds[best_name], best_name)

    print("\n" + "=" * 65)
    print("Training complete. All artifacts saved to ml/")
    print("=" * 65)


if __name__ == "__main__":
    train_and_save()