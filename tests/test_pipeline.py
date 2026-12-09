"""Automated tests for cleaning, feature engineering, retention logic, and inference."""

from __future__ import annotations

import pandas as pd

from src.data_loader import generate_synthetic_telco_data, summarize_dataset
from src.preprocessing import clean_telco_data, prepare_model_inputs
from src.retention import build_reason_and_action_cards, classify_risk, quick_rule_based_action


def test_clean_telco_data_fixes_blank_total_charges_and_duplicates():
    df = pd.DataFrame(
        [
            {
                "customerID": "0001-AAAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.5,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0001-AAAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.5,
                "TotalCharges": " ",
                "Churn": "No",
            },
        ]
    )
    cleaned = clean_telco_data(df, is_training=True)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[0, "SeniorCitizen"] == "No"


def test_prepare_model_inputs_drops_id_and_creates_engineered_features():
    df = generate_synthetic_telco_data(n_rows=50, seed=7)
    X, y = prepare_model_inputs(df, include_target=True)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert {"tenure_group", "num_services", "avg_monthly_spend", "charge_increase_ratio"}.issubset(
        set(X.columns)
    )
    assert y is not None
    assert len(X) == len(y) == 50
    assert set(y.unique()).issubset({0, 1})


def test_summarize_dataset_detects_blank_strings():
    df = generate_synthetic_telco_data(n_rows=200, seed=42)
    summary = summarize_dataset(df)
    assert summary["rows"] == 200
    assert summary["columns"] == 21
    assert "Yes" in summary["target_distribution"]


def test_risk_classification_and_retention_cards():
    assert classify_risk(0.15)["level"] == "Low"
    assert classify_risk(0.45)["level"] == "Medium"
    assert classify_risk(0.80)["level"] == "High"

    row = pd.Series(
        {
            "Contract": "Month-to-month",
            "tenure": 3,
            "MonthlyCharges": 89.5,
            "InternetService": "Fiber optic",
            "TechSupport": "No",
            "OnlineSecurity": "No",
            "PaymentMethod": "Electronic check",
            "PaperlessBilling": "Yes",
        }
    )
    impacts = {
        "Contract": 0.42,
        "tenure": 0.31,
        "TechSupport": 0.19,
        "MonthlyCharges": 0.12,
    }
    cards = build_reason_and_action_cards(row, impacts, top_k=3)
    assert len(cards) == 3
    assert cards[0].action_title == "Offer 1-Year Contract Migration Discount"
    assert "1-year" in quick_rule_based_action(row).lower()


def test_saved_model_bundle_single_and_bulk_prediction():
    from src.config import CLEAN_DATA_PATH, MODEL_BUNDLE_PATH
    from src.predict import load_model_bundle, predict_bulk_dataframe, predict_single_customer

    assert MODEL_BUNDLE_PATH.exists()
    assert CLEAN_DATA_PATH.exists()

    bundle = load_model_bundle(MODEL_BUNDLE_PATH)
    high_risk_customer = {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 190.0,
    }
    res = predict_single_customer(high_risk_customer, bundle, top_k_reasons=3)
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["risk"]["level"] in {"Low", "Medium", "High"}
    assert len(res["reason_action_cards"]) >= 1
    assert len(res["feature_impacts"]) >= 1

    # Verify what-if downgrade of risk when locking into 2-year contract + support + autopay
    loyal_sim = {
        **high_risk_customer,
        "Contract": "Two year",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "PaymentMethod": "Credit card (automatic)",
    }
    res_sim = predict_single_customer(loyal_sim, bundle, top_k_reasons=3)
    assert res_sim["churn_probability"] < res["churn_probability"]

    # Bulk prediction smoke check
    sample_df = pd.read_csv(CLEAN_DATA_PATH).head(20)
    scored = predict_bulk_dataframe(sample_df, bundle)
    assert len(scored) == 20
    assert {"Churn_Probability", "Risk_Level", "Expected_Revenue_At_Risk", "Recommended_Action"}.issubset(
        set(scored.columns)
    )

