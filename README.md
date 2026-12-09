# Customer Churn Prediction & Retention Intelligence

An end-to-end machine learning project and interactive **Streamlit** dashboard built on the Telco Customer Churn dataset (~7,043 records). It predicts customer churn probability, explains *why* each customer is at risk using **SHAP**, simulates plan changes in a **What-If Simulator**, and prioritizes high-risk, high-value customers with tailored retention offers.

## Folder Structure

```
churn-project/
├── data/                  # Raw & cleaned Telco Customer Churn CSVs
├── notebooks/             # Exploratory & modeling walkthrough notebook
├── src/                   # Modular cleaning, feature engineering, training, SHAP, retention
├── models/                # Saved joblib bundle & evaluation metadata JSON
├── tests/                 # Automated pytest test suite
├── app.py                 # Streamlit web dashboard
├── requirements.txt
└── README.md
```

## Features Implemented

### Core Features
1. **Home Dashboard:** Total customers, churn rate, monthly/annual revenue at risk, and global SHAP drivers.
2. **Data Insights:** Interactive Plotly visualizations filtered by Contract, Internet Service, and Payment Method.
3. **Single Prediction:** Real-time risk scoring for an individual customer profile.
4. **Bulk Prediction:** Upload any customer CSV and download scored results with risk tiers and actions.
5. **Model Comparison:** Side-by-side Accuracy, Precision, Recall, F1, ROC-AUC, ROC curves, and confusion matrices for Logistic Regression, Decision Tree, Random Forest, and XGBoost (tuned via `GridSearchCV` + `SMOTE` on training folds only).

### Standout Features
6. **Color-Coded Risk Levels:** Low (<35%), Medium (35%–65%), High (>65%).
7. **SHAP Reason Cards:** Top per-customer drivers explaining *why* a customer may churn.
8. **Retention Suggestions:** Actionable offers matched directly to each customer's top churn reasons.
9. **What-If Simulator:** Adjust contract, tech support, security, payment method, or monthly price to preview churn reduction in real time.
10. **Priority Outreach List:** Ranks high-risk, high-value customers by expected annual revenue at risk with CSV export.

## Quickstart

```bash
# 1. Create & activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run training pipeline (downloads dataset, cleans, tunes 4 models, saves joblib + SHAP)
python -m src.train

# 4. Run tests
pytest -v

# 5. Launch Streamlit dashboard
streamlit run app.py
```

## Deploying to Streamlit Community Cloud
1. Push this repository to GitHub (including `models/churn_bundle.joblib` and `models/model_metadata.json`, or let `app.py` trigger training on first boot).
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repo.
3. Set the main file path to `app.py` and click **Deploy**.
