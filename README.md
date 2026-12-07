# ChurnGuard: Customer Churn Prediction

ChurnGuard predicts which telecom customers are about to leave, explains why, and recommends the retention offer that lowers the risk most.

- **ML model:** calibrated Random Forest, chosen over Logistic Regression and XGBoost with 5-fold CV
- **Backend:** FastAPI (`/api/predict`, `/api/predict/batch`, `/api/metrics`, auto docs at `/docs`)
- **Frontend:** single HTML page with 4 tabs: Predict, Batch scoring, Model performance, Business case
- **Deployment:** Dockerfile + `render.yaml` (Render free tier) or Hugging Face Spaces

## Results (held-out test set, 1,409 customers)

| Metric | Value |
|---|---|
| ROC-AUC | 0.845 |
| Accuracy | 79.4% (baseline "nobody churns" = 73.5%) |
| Recall (churners caught) | 59.6% |
| Precision | 61.6% |
| F1 | 0.606 |
| Brier score (calibration) | 0.136 |

| Model | 5-fold CV ROC-AUC |
|---|---|
| Logistic Regression | 0.847 ± 0.011 |
| **Random Forest** | **0.848 ± 0.010** |
| XGBoost | 0.846 ± 0.011 |

The decision threshold (0.447) was tuned for the best F1 on a validation split, because the classes are imbalanced (26.5% churn).

## Project structure

```
churn/
├── app/
│   ├── main.py          # FastAPI app: endpoints, risk drivers, what-if recommendations
│   └── features.py      # feature engineering shared by training and serving
├── data/telco_churn.csv # IBM Telco Customer Churn (7,043 customers)
├── model/
│   └── metrics.json     # churn_model.joblib is created by train.py (Docker runs it at build)
├── static/
│   ├── index.html       # the web UI
│   └── sample_customers.csv
├── train.py             # full training pipeline
├── requirements.txt
├── Dockerfile
└── render.yaml
```

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py                       # optional: retrains and rewrites model/
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the app and http://127.0.0.1:8000/docs for the API docs.

## Deploy (free)

### Option A: Render
1. Push the `churn` folder to a new GitHub repo.
2. Go to render.com, then **New → Blueprint** (or **New → Web Service**), and pick the repo.
3. Render reads `render.yaml` and builds the Dockerfile. After a few minutes you get a public link like `https://churnguard.onrender.com`.
4. Note: the free tier sleeps after 15 minutes idle. Open the link a minute before the presentation so it wakes up.

### Option B: Hugging Face Spaces
1. Create a new Space, choose **Docker** as the SDK.
2. Upload all project files.
3. Add this block at the top of the Space's README.md:
   ```
   ---
   title: ChurnGuard
   sdk: docker
   app_port: 8000
   ---
   ```

## How it works

1. **Data cleaning:** `TotalCharges` has blanks for brand-new customers; they are set to 0.
2. **Feature engineering:** number of add-on services, average monthly spend, and tenure groups.
3. **Preprocessing:** StandardScaler for numbers and OneHotEncoder for categories inside one sklearn Pipeline, so the API applies exactly the same steps as training.
4. **Imbalance:** balanced class weights plus a tuned decision threshold.
5. **Calibration:** isotonic calibration, so a "70%" score really means about 70%. This makes "expected churners" and "revenue at risk" meaningful (on the 200-customer sample: 54.9 predicted vs 57 actual).
6. **Explainability:** permutation importance (global) and data-backed risk drivers (per customer).
7. **What-if recommendations:** the API re-scores the customer with one change at a time (1-year contract, auto-pay, tech support, online security) and ranks the offers by how much they reduce risk.

## Limitations

- Trained on a public US dataset; a real operator needs retraining on its own data.
- About 4 in 10 churners are still missed, and about 4 in 10 flagged customers would have stayed.
- No usage, complaint, or call-center data, which are strong churn signals in practice.
- What-if results are correlations, not proven causal effects; confirm offers with an A/B test.
- Needs retraining over time (model drift), plus authentication and encryption before handling real customer data.
- The sample CSV comes from the same dataset the model was trained on, so it is for demos only, not for measuring accuracy.
