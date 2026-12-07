"""
Train the customer-churn model.

Steps:
  1. Load + clean the IBM Telco Customer Churn dataset
  2. Feature engineering
  3. Compare Logistic Regression / Random Forest / XGBoost with 5-fold CV (ROC-AUC)
  4. Fit the best model, tune the decision threshold (best F1 on validation)
  5. Evaluate on a held-out test set and save model + metrics

Run:  python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from app.features import CATEGORICAL, NUMERIC, add_features

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "telco_churn.csv"
OUT = ROOT / "model"
OUT.mkdir(exist_ok=True)
SEED = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    # TotalCharges has blank strings for brand-new customers (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns=["customerID"])


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def main():
    df = load_data()
    X = add_features(df.drop(columns=["Churn"]))
    y = df["Churn"]
    print(f"Rows: {len(df)} | churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
        "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                 eval_metric="logloss", random_state=SEED, n_jobs=-1),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    comparison = []
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        comparison.append({"model": name, "cv_auc_mean": round(scores.mean(), 4),
                           "cv_auc_std": round(scores.std(), 4)})
        print(f"{name:20s} CV ROC-AUC = {scores.mean():.4f} ± {scores.std():.4f}")

    best_name = max(comparison, key=lambda r: r["cv_auc_mean"])["model"]
    print(f"Best model: {best_name}")

    # Tune threshold on a validation split carved from the training data
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)
    # Calibrate probabilities so "expected churners" and "revenue at risk" are realistic
    def final_model():
        return CalibratedClassifierCV(
            Pipeline([("prep", make_preprocessor()), ("clf", candidates[best_name])]),
            method="isotonic", cv=5)

    tune_pipe = final_model()
    tune_pipe.fit(X_tr, y_tr)
    p, r, t = precision_recall_curve(y_val, tune_pipe.predict_proba(X_val)[:, 1])
    f1 = 2 * p * r / (p + r + 1e-9)
    threshold = float(t[np.argmax(f1[:-1])])
    print(f"Tuned threshold: {threshold:.3f}")

    # Final fit on the full training set
    model = final_model()
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    fpr, tpr, _ = roc_curve(y_test, proba)
    idx = np.linspace(0, len(fpr) - 1, 40).astype(int)

    from sklearn.metrics import brier_score_loss
    metrics = {
        "best_model": best_name,
        "calibrated": True,
        "brier_score": round(brier_score_loss(y_test, proba), 4),
        "mean_predicted_churn": round(float(proba.mean()), 4),
        "threshold": round(threshold, 3),
        "test": {
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "confusion_matrix": cm.tolist(),
        },
        "baseline_accuracy_always_no_churn": round(1 - y_test.mean(), 4),
        "comparison": comparison,
        "roc_curve": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
        "dataset": {"rows": int(len(df)), "churn_rate": round(float(y.mean()), 4),
                    "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
    }

    # Model-agnostic global importance (on raw input columns)
    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED, n_jobs=-1)
    importance = sorted(
        [{"feature": c, "importance": round(float(v), 4)}
         for c, v in zip(X_test.columns, imp.importances_mean)],
        key=lambda d: d["importance"], reverse=True)
    metrics["feature_importance"] = importance[:12]

    # Churn rate by key segments (for the insights page)
    segs = {}
    for col in ["Contract", "InternetService", "PaymentMethod", "TenureGroup"]:
        s = pd.concat([X[col], y], axis=1).groupby(col)["Churn"].agg(["mean", "count"])
        segs[col] = [{"segment": str(k), "churn_rate": round(float(v["mean"]), 4),
                      "customers": int(v["count"])} for k, v in s.iterrows()]
    metrics["segments"] = segs

    joblib.dump({"model": model, "threshold": threshold, "name": best_name}, OUT / "churn_model.joblib", compress=3)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
