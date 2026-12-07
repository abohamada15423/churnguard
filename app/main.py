"""ChurnGuard API — FastAPI backend serving the churn model and the web UI.

Run locally:  uvicorn app.main:app --reload
Docs:         http://127.0.0.1:8000/docs
"""
import io
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.features import add_features

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / "model" / "churn_model.joblib")
MODEL, THRESHOLD, MODEL_NAME = bundle["model"], bundle["threshold"], bundle["name"]
METRICS = json.loads((ROOT / "model" / "metrics.json").read_text())

app = FastAPI(title="ChurnGuard API", version="1.0.0",
              description="Predict telecom customer churn and suggest retention actions.")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

YesNo = Literal["Yes", "No"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: YesNo = "No"
    Dependents: YesNo = "No"
    tenure: int = Field(12, ge=0, le=100)
    PhoneService: YesNo = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YesNo = "Yes"
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = Field(70.0, ge=0, le=500)
    TotalCharges: float | None = Field(None, ge=0, description="Defaults to tenure × MonthlyCharges")


def risk_level(p: float) -> str:
    if p >= THRESHOLD:
        return "High"
    if p >= THRESHOLD * 0.6:
        return "Medium"
    return "Low"


def predict_df(raw: pd.DataFrame):
    # clip: never claim 0% or 100% certainty
    return MODEL.predict_proba(add_features(raw))[:, 1].clip(0.01, 0.99)


def drivers(c: dict) -> list[str]:
    """Human-readable risk drivers backed by the churn rates in the training data."""
    out = []
    if c["Contract"] == "Month-to-month":
        out.append("Month-to-month contract (≈43% churn vs ≈3% on two-year)")
    if c["tenure"] <= 12:
        out.append("New customer: first-year churn is ≈47% vs ≈17% after year one")
    if c["InternetService"] == "Fiber optic":
        out.append("Fiber optic customers churn ≈42% vs ≈19% on DSL")
    if c["PaymentMethod"] == "Electronic check":
        out.append("Electronic check payers churn ≈45% (highest payment method)")
    if c["TechSupport"] == "No":
        out.append("No tech support (≈42% churn vs ≈15% with it)")
    if c["OnlineSecurity"] == "No":
        out.append("No online security (≈42% churn vs ≈15% with it)")
    if c["MonthlyCharges"] >= 80:
        out.append("High monthly bill ≥ $80 (≈34% churn vs ≈22%)")
    return out


def what_if(c: dict, base: float) -> list[dict]:
    """Re-score the customer under realistic retention actions (model-based counterfactuals)."""
    actions = []
    if c["Contract"] == "Month-to-month":
        actions.append(("Offer a discounted 1-year contract", {"Contract": "One year"}))
    if c["PaymentMethod"] in ("Electronic check", "Mailed check"):
        actions.append(("Move to automatic credit-card payment",
                        {"PaymentMethod": "Credit card (automatic)"}))
    if c["InternetService"] != "No":
        if c["TechSupport"] == "No":
            actions.append(("Add free Tech Support for 3 months", {"TechSupport": "Yes"}))
        if c["OnlineSecurity"] == "No":
            actions.append(("Bundle Online Security", {"OnlineSecurity": "Yes"}))
    rows = [{**c, **change} for _, change in actions]
    if not rows:
        return []
    probs = predict_df(pd.DataFrame(rows))
    res = [{"action": a, "new_probability": round(float(p), 4),
            "reduction": round(float(base - p), 4)} for (a, _), p in zip(actions, probs)]
    return sorted(res, key=lambda r: r["reduction"], reverse=True)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "threshold": round(THRESHOLD, 3)}


@app.get("/api/metrics")
def metrics():
    return METRICS


@app.post("/api/predict")
def predict(customer: Customer):
    c = customer.model_dump()
    if c["TotalCharges"] is None:
        c["TotalCharges"] = c["tenure"] * c["MonthlyCharges"]
    p = float(predict_df(pd.DataFrame([c]))[0])
    return {
        "churn_probability": round(p, 4),
        "will_churn": p >= THRESHOLD,
        "risk_level": risk_level(p),
        "threshold": round(THRESHOLD, 3),
        "revenue_at_risk_12m": round(p * c["MonthlyCharges"] * 12, 2),
        "drivers": drivers(c),
        "recommendations": what_if(c, p),
    }


REQUIRED = [f for f in Customer.model_fields if f != "TotalCharges"]


@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "Could not read the file. Upload a CSV.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Missing columns: {', '.join(missing)}")
    if len(df) > 20000:
        raise HTTPException(400, "Max 20,000 rows per upload.")
    if "TotalCharges" not in df.columns:
        df["TotalCharges"] = df["tenure"] * df["MonthlyCharges"]
    probs = predict_df(df)
    ids = df["customerID"] if "customerID" in df.columns else pd.Series(range(1, len(df) + 1))
    rows = [{"customerID": str(i), "churn_probability": round(float(p), 4),
             "risk_level": risk_level(float(p)), "MonthlyCharges": float(m),
             "Contract": ct, "tenure": int(t),
             "revenue_at_risk_12m": round(float(p * m * 12), 2)}
            for i, p, m, ct, t in zip(ids, probs, df["MonthlyCharges"], df["Contract"], df["tenure"])]
    rows.sort(key=lambda r: r["churn_probability"], reverse=True)
    high = [r for r in rows if r["risk_level"] == "High"]
    return {
        "summary": {
            "customers": len(rows),
            "high_risk": len(high),
            "medium_risk": sum(r["risk_level"] == "Medium" for r in rows),
            "expected_churners": round(float(probs.sum()), 1),
            "revenue_at_risk_12m": round(sum(r["revenue_at_risk_12m"] for r in rows), 2),
        },
        "customers": rows,
    }
