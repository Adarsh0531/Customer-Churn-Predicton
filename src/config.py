"""Project paths, schema definitions, and business constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

RAW_DATA_PATH = DATA_DIR / "telco_churn_raw.csv"
CLEAN_DATA_PATH = DATA_DIR / "telco_churn_clean.csv"
MODEL_BUNDLE_PATH = MODELS_DIR / "churn_bundle.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Public IBM Telco Customer Churn CSV mirrors (standard ~7,043 rows)
TELCO_DATA_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/plotly/datasets/master/telco-customer-churn.csv",
]

TARGET_COL = "Churn"
ID_COL = "customerID"

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services",
    "avg_monthly_spend",
    "charge_increase_ratio",
]

RISK_THRESHOLDS = {
    "low_max": 0.35,
    "medium_max": 0.65,
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
