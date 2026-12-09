"""SHAP explainability utilities for global feature importance and per-customer reason attribution."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import shap

from src.config import CATEGORICAL_COLS, NUMERIC_COLS


def _extract_positive_class_shap(raw_shap_values, n_features: int) -> np.ndarray:
    """Normalize SHAP output across TreeExplainer/LinearExplainer versions to shape (n_samples, n_features)."""
    if isinstance(raw_shap_values, list):
        arr = np.asarray(raw_shap_values[1] if len(raw_shap_values) > 1 else raw_shap_values[0])
    else:
        arr = np.asarray(raw_shap_values)

    if arr.ndim == 3:
        # Shape (n_samples, n_features, 2) -> class 1
        arr = arr[:, :, 1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, n_features)
    return arr


def _map_transformed_to_original(transformed_names: List[str]) -> List[str]:
    """Map ColumnTransformer output names (num__x, cat__col_val) back to original column names."""
    known_cols = sorted(CATEGORICAL_COLS + NUMERIC_COLS, key=len, reverse=True)
    mapped: List[str] = []
    for name in transformed_names:
        stripped = name.split("__", 1)[-1]
        matched = stripped
        for col in known_cols:
            if stripped == col or stripped.startswith(f"{col}_"):
                matched = col
                break
        mapped.append(matched)
    return mapped


def build_shap_explainer(model, X_background_transformed: np.ndarray):
    """Create the appropriate SHAP explainer for the winning model."""
    model_name = type(model).__name__
    if model_name in {"XGBClassifier", "RandomForestClassifier", "DecisionTreeClassifier"}:
        return shap.TreeExplainer(model)
    if model_name == "LogisticRegression":
        return shap.LinearExplainer(model, X_background_transformed)
    return shap.KernelExplainer(model.predict_proba, X_background_transformed[:100])


def compute_global_shap_importance(
    model,
    preprocessor,
    X_sample: pd.DataFrame,
    max_rows: int = 400,
) -> pd.DataFrame:
    """Compute mean(|SHAP|) aggregated by original feature across a sample dataframe."""
    sample = X_sample.iloc[:max_rows].copy()
    X_trans = preprocessor.transform(sample)
    feature_names = list(preprocessor.get_feature_names_out())
    orig_mapping = _map_transformed_to_original(feature_names)

    explainer = build_shap_explainer(model, X_trans)
    raw_vals = explainer.shap_values(X_trans)
    shap_matrix = _extract_positive_class_shap(raw_vals, X_trans.shape[1])

    # Group transformed columns belonging to the same original feature before taking abs mean
    df_shap = pd.DataFrame(shap_matrix, columns=orig_mapping)
    grouped_shap = df_shap.T.groupby(level=0).sum().T
    importance = grouped_shap.abs().mean().sort_values(ascending=False).reset_index()
    importance.columns = ["feature", "mean_abs_shap"]
    return importance


def explain_single_customer(
    model,
    preprocessor,
    X_row: pd.DataFrame,
    X_background_transformed: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute per-feature SHAP contributions for a single customer row."""
    X_trans = preprocessor.transform(X_row)
    feature_names = list(preprocessor.get_feature_names_out())
    orig_mapping = _map_transformed_to_original(feature_names)

    bg = X_background_transformed if X_background_transformed is not None else X_trans
    explainer = build_shap_explainer(model, bg)
    raw_vals = explainer.shap_values(X_trans)
    shap_row = _extract_positive_class_shap(raw_vals, X_trans.shape[1])[0]

    impacts: Dict[str, float] = {}
    for orig_col, val in zip(orig_mapping, shap_row):
        impacts[orig_col] = impacts.get(orig_col, 0.0) + float(val)
    return impacts
