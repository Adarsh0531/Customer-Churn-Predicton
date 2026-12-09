"""Dataset loading, downloading, synthetic fallback, and initial inspection."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ID_COL, RANDOM_STATE, RAW_DATA_PATH, TARGET_COL, TELCO_DATA_URLS

logger = logging.getLogger(__name__)


def generate_synthetic_telco_data(n_rows: int = 7043, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a realistic synthetic dataset matching the IBM Telco Customer Churn schema."""
    rng = np.random.default_rng(seed)

    customer_ids = [f"{rng.integers(1000, 9999)}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}" for _ in range(n_rows)]
    gender = rng.choice(["Female", "Male"], size=n_rows)
    senior = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])

    tenure = rng.integers(0, 73, size=n_rows)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.21, 0.24],
    )
    # Longer contracts correlate with longer tenure
    tenure = np.where(contract == "Two year", np.clip(tenure + 24, 1, 72), tenure)
    tenure = np.where(contract == "One year", np.clip(tenure + 10, 1, 72), tenure)

    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.47, 0.53]),
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_rows,
        p=[0.44, 0.34, 0.22],
    )

    def internet_addon(prob_yes: float) -> np.ndarray:
        vals = rng.choice(["Yes", "No"], size=n_rows, p=[prob_yes, 1.0 - prob_yes])
        return np.where(internet_service == "No", "No internet service", vals)

    online_security = internet_addon(0.36)
    online_backup = internet_addon(0.44)
    device_protection = internet_addon(0.44)
    tech_support = internet_addon(0.37)
    streaming_tv = internet_addon(0.49)
    streaming_movies = internet_addon(0.49)

    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    base_charge = np.where(phone_service == "Yes", 20.0, 0.0)
    base_charge += np.where(multiple_lines == "Yes", 5.0, 0.0)
    base_charge += np.where(internet_service == "DSL", 25.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 50.0, 0.0)
    for addon in [online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]:
        base_charge += np.where(addon == "Yes", 8.0, 0.0)

    monthly_charges = np.round(np.clip(base_charge + rng.normal(0, 4.5, size=n_rows), 18.25, 118.75), 2)
    total_charges_num = np.round(monthly_charges * np.maximum(tenure, 1) * rng.uniform(0.95, 1.05, size=n_rows), 2)
    # Match real dataset quirk: tenure == 0 has blank string TotalCharges
    total_charges = np.where(tenure == 0, " ", total_charges_num.astype(str))

    # Realistic log-odds churn model
    logit = (
        -1.35
        + 1.35 * (contract == "Month-to-month")
        - 0.70 * (contract == "Two year")
        + 0.75 * (internet_service == "Fiber optic")
        + 0.45 * (payment_method == "Electronic check")
        - 0.55 * (online_security == "Yes")
        - 0.55 * (tech_support == "Yes")
        + 0.30 * (paperless_billing == "Yes")
        + 0.25 * (senior == 1)
        - 0.032 * tenure
        + 0.012 * (monthly_charges - 60.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )


def download_telco_dataset(output_path: Path = RAW_DATA_PATH) -> Tuple[Path, str]:
    """Download the Telco Customer Churn CSV from public mirrors, or generate synthetic fallback."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for url in TELCO_DATA_URLS:
        try:
            logger.info("Attempting download from %s", url)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                content = resp.read()
            output_path.write_bytes(content)
            df = pd.read_csv(output_path)
            if ID_COL in df.columns and TARGET_COL in df.columns and len(df) > 1000:
                logger.info("Downloaded Telco dataset (%d rows) from %s", len(df), url)
                return output_path, f"downloaded ({url})"
        except Exception as exc:
            logger.warning("Failed to download from %s: %s", url, exc)

    logger.warning("All download URLs failed; generating synthetic Telco dataset fallback.")
    df_synth = generate_synthetic_telco_data()
    df_synth.to_csv(output_path, index=False)
    return output_path, "synthetic_fallback"


def load_raw_data(path: Path = RAW_DATA_PATH, force_download: bool = False) -> Tuple[pd.DataFrame, str]:
    """Load raw dataset from disk, downloading if not already present."""
    if force_download or not path.exists():
        _, source = download_telco_dataset(path)
    else:
        source = "cached_local_csv"
    df = pd.read_csv(path)
    return df, source


def summarize_dataset(df: pd.DataFrame) -> dict:
    """Compute column types, missing/blank value counts, duplicates, and target distribution."""
    blank_counts = {}
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        is_str = pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object
        blanks = int((df[col].astype(str).str.strip() == "").sum()) if is_str else 0
        if nulls + blanks > 0:
            blank_counts[col] = {"nulls": nulls, "blank_strings": blanks}

    target_dist = (
        df[TARGET_COL].value_counts(dropna=False).to_dict() if TARGET_COL in df.columns else {}
    )
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_or_blank": blank_counts,
        "target_distribution": {str(k): int(v) for k, v in target_dist.items()},
    }
