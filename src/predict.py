"""Inference utilities for single prediction, bulk scoring, what-if simulation, and priority ranking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COL, METADATA_PATH, MODEL_BUNDLE_PATH
from src.explainer import explain_single_customer
from src.preprocessing import clean_telco_data, prepare_model_inputs
from src.retention import (
    RetentionAction,
    build_reason_and_action_cards,
    classify_risk,
    quick_rule_based_action,
)


def load_model_bundle(bundle_path: Path = MODEL_BUNDLE_PATH) -> Dict[str, Any]:
    """Load the saved preprocessor, classifier, and SHAP background data."""
    return joblib.load(bundle_path)


def load_model_metadata(metadata_path: Path = METADATA_PATH) -> Dict[str, Any]:
    """Load training metrics, dataset summary, and global SHAP importance."""
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def predict_single_customer(
    customer_dict: dict,
    bundle: Dict[str, Any],
    top_k_reasons: int = 3,
) -> Dict[str, Any]:
    """Score one customer, determine risk tier, compute SHAP reasons, and match retention actions."""
    raw_row = pd.DataFrame([customer_dict])
    X_row, _ = prepare_model_inputs(raw_row, include_target=False)

    preprocessor = bundle["preprocessor"]
    classifier = bundle["classifier"]
    background_X = bundle.get("background_X")

    X_trans = preprocessor.transform(X_row)
    prob = float(classifier.predict_proba(X_trans)[0, 1])
    risk = classify_risk(prob)

    # Combine raw customer fields with engineered features for human-readable reason cards
    cleaned_row = clean_telco_data(raw_row, is_training=False).iloc[0]
    impacts = explain_single_customer(classifier, preprocessor, X_row, background_X)
    cards: List[RetentionAction] = build_reason_and_action_cards(cleaned_row, impacts, top_k=top_k_reasons)

    # Top sorted feature impacts for waterfall/bar visual
    sorted_impacts = sorted(impacts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]

    return {
        "churn_probability": prob,
        "risk": risk,
        "feature_impacts": dict(sorted_impacts),
        "reason_action_cards": cards,
        "monthly_charges": float(cleaned_row.get("MonthlyCharges", 0.0)),
        "annual_revenue_at_risk": float(cleaned_row.get("MonthlyCharges", 0.0)) * 12.0 * prob,
    }


def predict_bulk_dataframe(df: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
    """Score an entire dataframe of customers and enrich with risk tiers, value at risk, and actions."""
    cleaned = clean_telco_data(df, is_training=False)
    X, _ = prepare_model_inputs(cleaned, include_target=False)

    preprocessor = bundle["preprocessor"]
    classifier = bundle["classifier"]

    X_trans = preprocessor.transform(X)
    probs = classifier.predict_proba(X_trans)[:, 1]

    out = cleaned.copy()
    if ID_COL not in out.columns:
        out.insert(0, ID_COL, [f"CUST-{i + 1:05d}" for i in range(len(out))])

    out["Churn_Probability"] = np.round(probs, 4)
    out["Churn_Risk_%"] = np.round(probs * 100.0, 1)
    out["Risk_Level"] = [classify_risk(float(p))["level"] for p in probs]
    out["Annual_Value"] = np.round(out["MonthlyCharges"] * 12.0, 2)
    out["Expected_Revenue_At_Risk"] = np.round(out["Annual_Value"] * out["Churn_Probability"], 2)
    out["Recommended_Action"] = [quick_rule_based_action(row) for _, row in out.iterrows()]
    return out
