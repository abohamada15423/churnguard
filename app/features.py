"""Feature engineering shared by training and the API (so they never drift apart)."""
import pandas as pd

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices", "AvgMonthlySpend"]
CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
               "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
               "Contract", "PaperlessBilling", "PaymentMethod", "TenureGroup"]


def tenure_group(t: float) -> str:
    if t <= 6:
        return "0-6 months"
    if t <= 12:
        return "7-12 months"
    if t <= 24:
        return "1-2 years"
    if t <= 48:
        return "2-4 years"
    return "4+ years"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["NumServices"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["TenureGroup"] = df["tenure"].apply(tenure_group)
    return df[NUMERIC + CATEGORICAL]
