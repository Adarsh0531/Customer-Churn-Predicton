"""Risk tier classification, SHAP reason cards, and retention recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from src.config import RISK_THRESHOLDS


@dataclass
class RetentionAction:
    """A concrete reason-matched retention recommendation."""

    reason_title: str
    reason_detail: str
    impact_score: float
    action_title: str
    action_detail: str
    estimated_save_lift: str


def classify_risk(probability: float) -> dict:
    """Map churn probability [0, 1] to Low / Medium / High risk metadata."""
    if probability < RISK_THRESHOLDS["low_max"]:
        return {
            "level": "Low",
            "color": "#16a34a",
            "bg_color": "#dcfce7",
            "badge": "🟢 Low Risk",
        }
    if probability < RISK_THRESHOLDS["medium_max"]:
        return {
            "level": "Medium",
            "color": "#d97706",
            "bg_color": "#fef3c7",
            "badge": "🟡 Medium Risk",
        }
    return {
        "level": "High",
        "color": "#dc2626",
        "bg_color": "#fee2e2",
        "badge": "🔴 High Risk",
    }


def _match_retention_rule(feature: str, row: pd.Series) -> tuple[str, str, str, str, str]:
    """Map an original feature name and customer values to a reason + retention suggestion."""
    contract = str(row.get("Contract", ""))
    tenure = float(row.get("tenure", 0))
    monthly = float(row.get("MonthlyCharges", 0))
    internet = str(row.get("InternetService", ""))
    tech_support = str(row.get("TechSupport", ""))
    security = str(row.get("OnlineSecurity", ""))
    payment = str(row.get("PaymentMethod", ""))
    paperless = str(row.get("PaperlessBilling", ""))

    if feature == "Contract" and contract == "Month-to-month":
        return (
            "Flexible Month-to-Month Contract",
            "Customer has no long-term lock-in, which strongly correlates with sudden churn.",
            "Offer 1-Year Contract Migration Discount",
            "Propose a 15% monthly discount or 1 free month to switch to a 1-year contract.",
            "High (~20-30% risk drop)",
        )
    if feature in ("tenure", "tenure_group") and tenure <= 12:
        return (
            f"Early Lifecycle Customer ({int(tenure)} months)",
            "Customers in their first 12 months have the highest drop-off rate.",
            "Launch 90-Day Onboarding Check-In",
            "Assign a proactive onboarding call and waive setup/addon fees for 2 billing cycles.",
            "Medium-High (~12-18% risk drop)",
        )
    if feature == "InternetService" and internet == "Fiber optic":
        return (
            "Fiber Optic Service Sensitivity",
            "Fiber optic customers often churn due to higher pricing or speed/reliability expectations.",
            "Speed & Price Lock Guarantee",
            "Provide a complimentary Wi-Fi 6 router check + 12-month rate lock guarantee.",
            "Medium (~10-15% risk drop)",
        )
    if feature == "TechSupport" and tech_support == "No":
        return (
            "No Technical Support Add-on",
            "Customers without Tech Support resolve issues slower and churn more often.",
            "Bundle Free Tech Support (3 Months)",
            "Grant 3 months of complimentary priority Tech Support, then $4/mo loyalty pricing.",
            "Medium (~10-14% risk drop)",
        )
    if feature == "OnlineSecurity" and security == "No":
        return (
            "No Online Security Protection",
            "Lack of security add-ons reduces ecosystem stickiness.",
            "Complimentary Online Security Trial",
            "Activate a free 60-day Online Security suite trial with one-click opt-in.",
            "Medium (~8-12% risk drop)",
        )
    if feature == "PaymentMethod" and payment == "Electronic check":
        return (
            "Manual Electronic Check Payment",
            "Electronic check users experience higher billing friction and churn than autopay users.",
            "Autopay Enrollment Credit",
            "Offer a $10 one-time bill credit + $3/mo discount for switching to automatic card/bank pay.",
            "Medium (~8-12% risk drop)",
        )
    if feature in ("MonthlyCharges", "avg_monthly_spend", "charge_increase_ratio") and monthly >= 70:
        return (
            f"High Monthly Spend (${monthly:.2f}/mo)",
            "Elevated monthly bills increase price sensitivity and competitor switching.",
            "Right-Size Plan & Loyalty Rebate",
            "Review unused add-ons and offer a personalized $10/mo loyalty credit for 6 months.",
            "Medium-High (~12-16% risk drop)",
        )
    if feature == "PaperlessBilling" and paperless == "Yes":
        return (
            "Digital-Only Billing Engagement",
            "Paperless customers frequently compare competing offers online.",
            "In-App Loyalty Perks Reminder",
            "Send personalized value summary + streaming/data bonus via email & app.",
            "Low-Medium (~5-8% risk drop)",
        )

    val = row.get(feature, "N/A")
    return (
        f"Key Driver: {feature} ({val})",
        f"Model SHAP attribution flagged `{feature}` as increasing churn propensity.",
        "Proactive Retention Outreach",
        "Have a retention specialist reach out with a tailored loyalty perk or plan review.",
        "Medium (~8-12% risk drop)",
    )


def build_reason_and_action_cards(
    row: pd.Series,
    feature_impacts: Dict[str, float],
    top_k: int = 3,
) -> List[RetentionAction]:
    """Select top-k positive churn drivers from SHAP impacts and pair them with retention offers."""
    # Sort descending by positive contribution to churn probability
    positive_drivers = [(f, v) for f, v in feature_impacts.items() if v > 0]
    positive_drivers.sort(key=lambda item: item[1], reverse=True)

    # Fallback if customer is very low risk with few positive drivers
    if not positive_drivers:
        sorted_all = sorted(feature_impacts.items(), key=lambda item: abs(item[1]), reverse=True)
        positive_drivers = sorted_all[:top_k]

    cards: List[RetentionAction] = []
    seen_titles = set()
    for feat, impact in positive_drivers:
        r_title, r_detail, a_title, a_detail, lift = _match_retention_rule(feat, row)
        if a_title in seen_titles:
            continue
        seen_titles.add(a_title)
        cards.append(
            RetentionAction(
                reason_title=r_title,
                reason_detail=r_detail,
                impact_score=float(impact),
                action_title=a_title,
                action_detail=a_detail,
                estimated_save_lift=lift,
            )
        )
        if len(cards) >= top_k:
            break

    return cards


def quick_rule_based_action(row: pd.Series) -> str:
    """Fast single-line retention action string for bulk CSV exports and priority tables."""
    if str(row.get("Contract", "")) == "Month-to-month":
        return "Offer 15% discount on 1-year contract upgrade"
    if str(row.get("TechSupport", "")) == "No" and str(row.get("InternetService", "")) != "No":
        return "Provide 3-month free Tech Support bundle"
    if str(row.get("PaymentMethod", "")) == "Electronic check":
        return "Offer $10 credit to switch to Autopay"
    if float(row.get("MonthlyCharges", 0)) >= 80:
        return "Proactive plan right-sizing + $10/mo loyalty credit"
    if float(row.get("tenure", 0)) <= 12:
        return "90-day onboarding check-in + fee waiver"
    return "Send annual loyalty appreciation reward"
