"""Data cleaning, feature engineering, and scikit-learn preprocessing pipeline."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_COLS, ID_COL, NUMERIC_COLS, SERVICE_COLS, TARGET_COL

ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def _normalize_senior_citizen(series: pd.Series) -> pd.Series:
    """Convert SeniorCitizen 0/1 or string equivalents to 'No'/'Yes'."""
    mapping = {0: "No", 1: "Yes", "0": "No", "1": "Yes", "No": "No", "Yes": "Yes"}
    return series.map(lambda v: mapping.get(v, "No")).astype(str)


def _tenure_bucket(tenure: pd.Series) -> pd.Series:
    """Bin tenure months into lifecycle bands."""
    bins = [-1, 12, 24, 48, 1000]
    labels = ["0-12m", "13-24m", "25-48m", "49-72m+"]
    return pd.cut(tenure.clip(lower=0), bins=bins, labels=labels).astype(str)


def clean_telco_data(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Clean raw Telco dataframe: fix TotalCharges, normalize types, and drop duplicates."""
    cleaned = df.copy()

    # Strip whitespace in string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    if is_training:
        cleaned = cleaned.drop_duplicates()
        if ID_COL in cleaned.columns:
            cleaned = cleaned.drop_duplicates(subset=[ID_COL])

    # Coerce numeric columns
    cleaned["tenure"] = pd.to_numeric(cleaned.get("tenure", 0), errors="coerce").fillna(0).astype(int)
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned.get("MonthlyCharges", 0.0), errors="coerce")
    cleaned["TotalCharges"] = pd.to_numeric(cleaned.get("TotalCharges", np.nan), errors="coerce")

    # Fill missing MonthlyCharges with median if needed during bulk inference
    if cleaned["MonthlyCharges"].isna().any():
        median_mc = cleaned["MonthlyCharges"].median()
        cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].fillna(0.0 if np.isnan(median_mc) else median_mc)

    # Known Telco quirk: tenure == 0 has blank TotalCharges -> MonthlyCharges * tenure (0.0)
    missing_tc = cleaned["TotalCharges"].isna()
    if missing_tc.any():
        cleaned.loc[missing_tc, "TotalCharges"] = (
            cleaned.loc[missing_tc, "MonthlyCharges"] * cleaned.loc[missing_tc, "tenure"]
        )

    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = _normalize_senior_citizen(cleaned["SeniorCitizen"])

    if TARGET_COL in cleaned.columns and is_training:
        cleaned = cleaned[cleaned[TARGET_COL].isin(["Yes", "No"])].copy()

    return cleaned.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific churn features from cleaned Telco columns."""
    feat = df.copy()

    feat["tenure_group"] = _tenure_bucket(feat["tenure"])

    # Count active services subscribed by customer
    num_services = pd.Series(0, index=feat.index, dtype=int)
    if "PhoneService" in feat.columns:
        num_services += (feat["PhoneService"] == "Yes").astype(int)
    if "MultipleLines" in feat.columns:
        num_services += (feat["MultipleLines"] == "Yes").astype(int)
    if "InternetService" in feat.columns:
        num_services += (feat["InternetService"] != "No").astype(int)
    for col in ADDON_SERVICE_COLS:
        if col in feat.columns:
            num_services += (feat[col] == "Yes").astype(int)

    feat["num_services"] = num_services
    feat["avg_monthly_spend"] = np.where(
        feat["tenure"] > 0,
        feat["TotalCharges"] / feat["tenure"],
        feat["MonthlyCharges"],
    )
    feat["charge_increase_ratio"] = np.where(
        feat["avg_monthly_spend"] > 0,
        feat["MonthlyCharges"] / feat["avg_monthly_spend"],
        1.0,
    )
    return feat


def prepare_model_inputs(df: pd.DataFrame, include_target: bool = True) -> Tuple[pd.DataFrame, pd.Series | None]:
    """Run cleaning + feature engineering and split X (dropping customerID) and binary y."""
    cleaned = clean_telco_data(df, is_training=include_target)
    featured = engineer_features(cleaned)

    feature_cols = CATEGORICAL_COLS + NUMERIC_COLS
    for col in feature_cols:
        if col not in featured.columns:
            featured[col] = 0 if col in NUMERIC_COLS else "No"

    X = featured[feature_cols].copy()

    if include_target and TARGET_COL in featured.columns:
        y = (featured[TARGET_COL] == "Yes").astype(int)
        return X, y
    return X, None


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer for numerical scaling and categorical one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_expected_raw_columns() -> list[str]:
    """Return canonical input feature columns expected in uploaded CSVs (excluding ID/Target)."""
    return [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        *SERVICE_COLS,
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
    ]
