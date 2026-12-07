"""
Export a browser-ready version of the churn model for the static (GitHub Pages) demo.

Model: Logistic Regression (balanced) + isotonic calibration (5-fold), the same family that
scored 0.847 CV ROC-AUC in train.py. Everything the browser needs (scaler, one-hot
categories, coefficients, calibration curves, threshold, metrics) goes into docs/model.json.

Run:  python export_web_model.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from app.features import CATEGORICAL, NUMERIC, add_features

ROOT = Path(__file__).parent
SEED = 42


def make_model():
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    pipe = Pipeline([("prep", prep),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))])
    return CalibratedClassifierCV(pipe, method="isotonic", cv=5)


def export_member(cc):
    pipe = cc.estimator
    prep, lr = pipe.named_steps["prep"], pipe.named_steps["clf"]
    sc = prep.named_transformers_["num"]
    oh = prep.named_transformers_["cat"]
    iso = cc.calibrators[0]
    return {
        "mean": sc.mean_.round(8).tolist(),
        "scale": sc.scale_.round(8).tolist(),
        "categories": [[str(c) for c in cats] for cats in oh.categories_],
        "coef": lr.coef_[0].round(8).tolist(),
        "intercept": float(lr.intercept_[0]),
        "iso_x": iso.X_thresholds_.round(8).tolist(),
        "iso_y": iso.y_thresholds_.round(8).tolist(),
    }


def main():
    df = pd.read_csv(ROOT / "data" / "telco_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df["Churn"] == "Yes").astype(int)
    X = add_features(df.drop(columns=["customerID", "Churn"]))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)
    tm = make_model().fit(X_tr, y_tr)
    p, r, t = precision_recall_curve(y_val, tm.predict_proba(X_val)[:, 1])
    f1 = 2 * p * r / (p + r + 1e-9)
    threshold = float(t[np.argmax(f1[:-1])])

    model = make_model().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    idx = np.linspace(0, len(fpr) - 1, 40).astype(int)

    base = json.loads((ROOT / "model" / "metrics.json").read_text())
    metrics = {
        "best_model": "Logistic Regression (calibrated, runs in the browser)",
        "server_model": base["best_model"],
        "threshold": round(threshold, 3),
        "brier_score": round(brier_score_loss(y_test, proba), 4),
        "test": {
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        },
        "server_test": base["test"],
        "comparison": base["comparison"],
        "roc_curve": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
        "dataset": base["dataset"],
        "feature_importance": base["feature_importance"],
        "segments": base["segments"],
    }
    out = {
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "services": ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                     "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
        "threshold": threshold,
        "members": [export_member(cc) for cc in model.calibrated_classifiers_],
        "metrics": metrics,
        # a few reference predictions so the JS port can be checked against Python
        "check": {"rows": X_test.head(20).astype(str).to_dict(orient="records"),
                  "proba": proba[:20].round(6).tolist()},
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "model.json").write_text(json.dumps(out))
    print(json.dumps(metrics["test"], indent=1), "threshold", round(threshold, 3))


if __name__ == "__main__":
    main()
