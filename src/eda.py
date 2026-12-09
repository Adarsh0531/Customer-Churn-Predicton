"""Exploratory data analysis helpers and optional static chart export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import BASE_DIR, CLEAN_DATA_PATH
from src.data_loader import load_raw_data
from src.preprocessing import clean_telco_data


def compute_business_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Compute core executive KPIs from cleaned Telco data."""
    total_customers = int(len(df))
    churned = df[df["Churn"] == "Yes"] if "Churn" in df.columns else df.iloc[0:0]
    churn_count = int(len(churned))
    churn_rate = (churn_count / total_customers) if total_customers > 0 else 0.0
    monthly_rev_at_risk = float(churned["MonthlyCharges"].sum()) if churn_count > 0 else 0.0
    annual_rev_at_risk = monthly_rev_at_risk * 12.0
    avg_monthly_charge = float(df["MonthlyCharges"].mean()) if total_customers > 0 else 0.0
    avg_tenure = float(df["tenure"].mean()) if total_customers > 0 else 0.0

    return {
        "total_customers": total_customers,
        "churn_count": churn_count,
        "churn_rate": churn_rate,
        "monthly_revenue_at_risk": monthly_rev_at_risk,
        "annual_revenue_at_risk": annual_rev_at_risk,
        "avg_monthly_charge": avg_monthly_charge,
        "avg_tenure": avg_tenure,
    }


def export_static_eda_charts(output_dir: Path | None = None) -> Path:
    """Save Seaborn EDA summary charts to disk for reports and notebooks."""
    target_dir = output_dir or (BASE_DIR / "reports" / "figures")
    target_dir.mkdir(parents=True, exist_ok=True)

    if CLEAN_DATA_PATH.exists():
        df = pd.read_csv(CLEAN_DATA_PATH)
    else:
        raw_df, _ = load_raw_data()
        df = clean_telco_data(raw_df, is_training=True)

    sns.set_theme(style="whitegrid")

    # 1. Churn rate by Contract
    fig, ax = plt.subplots(figsize=(7, 4.5))
    contract_rates = (
        df.assign(churn_num=(df["Churn"] == "Yes").astype(int))
        .groupby("Contract", as_index=False)["churn_num"]
        .mean()
    )
    sns.barplot(data=contract_rates, x="Contract", y="churn_num", hue="Contract", legend=False, ax=ax)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Churn Rate")
    fig.tight_layout()
    fig.savefig(target_dir / "churn_by_contract.png", dpi=150)
    plt.close(fig)

    # 2. Tenure distribution by Churn
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False, ax=ax)
    ax.set_title("Tenure Distribution by Churn")
    fig.tight_layout()
    fig.savefig(target_dir / "tenure_by_churn.png", dpi=150)
    plt.close(fig)

    # 3. MonthlyCharges boxplot by Churn
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", legend=False, ax=ax)
    ax.set_title("Monthly Charges by Churn Status")
    fig.tight_layout()
    fig.savefig(target_dir / "monthly_charges_by_churn.png", dpi=150)
    plt.close(fig)

    return target_dir


if __name__ == "__main__":
    out = export_static_eda_charts()
    print(f"Exported EDA charts to {out}")
