"""End-to-end training, SMOTE balancing, GridSearchCV tuning, evaluation, SHAP, and saving."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    CLEAN_DATA_PATH,
    DATA_DIR,
    METADATA_PATH,
    MODEL_BUNDLE_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_raw_data, summarize_dataset
from src.explainer import compute_global_shap_importance
from src.preprocessing import build_preprocessor, clean_telco_data, prepare_model_inputs

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _get_model_specs() -> Dict[str, dict]:
    """Define the four candidate models and their hyperparameter search grids."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__max_depth": [4, 6, 8],
                "clf__min_samples_leaf": [15, 30],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [8, 12],
                "clf__min_samples_leaf": [5, 10],
            },
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1,
            ),
            "param_grid": {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
            },
        },
    }


def _downsample_curve(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 80) -> dict:
    """Downsample ROC curve coordinates for lightweight JSON storage."""
    if len(fpr) <= max_points:
        return {"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(y), 4) for y in tpr]}
    idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return {
        "fpr": [round(float(fpr[i]), 4) for i in idx],
        "tpr": [round(float(tpr[i]), 4) for i in idx],
    }


def run_training_pipeline(force_download: bool = False) -> Dict[str, Any]:
    """Execute the full ML pipeline: load, clean, split, SMOTE, tune, evaluate, SHAP, and save."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df, data_source = load_raw_data(force_download=force_download)
    raw_summary = summarize_dataset(raw_df)
    logger.info("Loaded dataset (%s): %d rows x %d cols", data_source, *raw_df.shape)

    clean_df = clean_telco_data(raw_df, is_training=True)
    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    logger.info("Saved cleaned data to %s (%d rows)", CLEAN_DATA_PATH, len(clean_df))

    X, y = prepare_model_inputs(raw_df, include_target=True)
    assert y is not None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    logger.info("Train/Test split: %d train, %d test (churn rate %.2f%%)", len(X_train), len(X_test), y.mean() * 100)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    model_specs = _get_model_specs()

    results: Dict[str, dict] = {}
    trained_pipelines: Dict[str, ImbPipeline] = {}

    for name, spec in model_specs.items():
        logger.info("Training & tuning %s with SMOTE + GridSearchCV...", name)
        pipe = ImbPipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", spec["estimator"]),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)

        best_pipe = grid.best_estimator_
        trained_pipelines[name] = best_pipe

        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc": round(float(grid.best_score_), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "roc_curve": _downsample_curve(fpr, tpr),
            "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
        }
        results[name] = metrics
        logger.info(
            "%s -> ROC-AUC: %.4f | F1: %.4f | Recall: %.4f | Precision: %.4f",
            name,
            metrics["roc_auc"],
            metrics["f1"],
            metrics["recall"],
            metrics["precision"],
        )

    best_model_name = max(results.keys(), key=lambda m: (results[m]["roc_auc"], results[m]["f1"]))
    best_pipe = trained_pipelines[best_model_name]
    best_preprocessor = best_pipe.named_steps["prep"]
    best_classifier = best_pipe.named_steps["clf"]
    logger.info("Selected best model: %s (ROC-AUC %.4f)", best_model_name, results[best_model_name]["roc_auc"])

    # Global SHAP importance on held-out test sample
    logger.info("Computing global SHAP feature importance...")
    global_shap_df = compute_global_shap_importance(best_classifier, best_preprocessor, X_test, max_rows=350)
    background_transformed = best_preprocessor.transform(X_train.iloc[:150])

    # Save joblib bundle containing preprocessor + classifier + background data
    bundle = {
        "best_model_name": best_model_name,
        "preprocessor": best_preprocessor,
        "classifier": best_classifier,
        "background_X": background_transformed,
        "feature_names": list(best_preprocessor.get_feature_names_out()),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    logger.info("Saved model bundle to %s", MODEL_BUNDLE_PATH)

    metadata = {
        "data_source": data_source,
        "dataset_summary": raw_summary,
        "clean_rows": int(len(clean_df)),
        "split_info": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 4),
        },
        "best_model_name": best_model_name,
        "model_results": results,
        "global_shap_importance": global_shap_df.to_dict(orient="records"),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model metadata to %s", METADATA_PATH)
    return metadata


if __name__ == "__main__":
    run_training_pipeline()
