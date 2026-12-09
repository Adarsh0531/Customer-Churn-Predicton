"""Streamlit Web Dashboard for Telco Customer Churn Prediction & Retention."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CLEAN_DATA_PATH, METADATA_PATH, MODEL_BUNDLE_PATH
from src.eda import compute_business_kpis
from src.predict import (
    load_model_bundle,
    load_model_metadata,
    predict_bulk_dataframe,
    predict_single_customer,
)
from src.preprocessing import get_expected_raw_columns
from src.retention import classify_risk
from src.train import run_training_pipeline

st.set_page_config(
    page_title="Retention Hub | Customer Churn Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_GROUPS = [
    (
        "Analyze",
        [
            ("Home Dashboard", "🏠"),
            ("Data Insights", "📊"),
            ("Model Comparison", "🏆"),
        ],
    ),
    (
        "Predict",
        [
            ("Single Prediction & What-If", "🎯"),
            ("Bulk Prediction", "📂"),
        ],
    ),
    (
        "Act",
        [
            ("Priority Outreach List", "📞"),
        ],
    ),
]


def inject_theme_css(dark_mode: bool) -> None:
    """Apply dark-glass or light theme styling, grouped pill nav, and active red gradient."""
    if dark_mode:
        app_bg = "#0b1120"
        text_color = "#f1f5f9"
        muted_color = "#94a3b8"
        sidebar_bg = "linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 24, 39, 0.96) 100%)"
        sidebar_border = "rgba(255, 255, 255, 0.08)"
        pill_bg = "rgba(255, 255, 255, 0.04)"
        pill_hover_bg = "rgba(239, 68, 68, 0.14)"
        pill_text = "#e2e8f0"
        card_bg = "rgba(30, 41, 59, 0.65)"
        card_border = "rgba(255, 255, 255, 0.1)"
        reason_bg = "rgba(127, 29, 29, 0.25)"
        action_bg = "rgba(30, 58, 138, 0.28)"
        breadcrumb_bg = "rgba(30, 41, 59, 0.72)"
    else:
        app_bg = "#f8fafc"
        text_color = "#0f172a"
        muted_color = "#475569"
        sidebar_bg = "linear-gradient(180deg, rgba(255, 255, 255, 0.92) 0%, rgba(241, 245, 249, 0.96) 100%)"
        sidebar_border = "rgba(15, 23, 42, 0.08)"
        pill_bg = "rgba(15, 23, 42, 0.04)"
        pill_hover_bg = "rgba(220, 38, 38, 0.09)"
        pill_text = "#1e293b"
        card_bg = "rgba(255, 255, 255, 0.85)"
        card_border = "rgba(15, 23, 42, 0.1)"
        reason_bg = "#fef2f2"
        action_bg = "#eff6ff"
        breadcrumb_bg = "#ffffff"

    css = f"""
    <style>
    .stApp {{
        background-color: {app_bg};
        color: {text_color};
    }}
    [data-testid="stSidebar"] {{
        background: {sidebar_bg};
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-right: 1px solid {sidebar_border};
    }}
    [data-testid="stSidebar"] * {{
        color: {text_color};
    }}
    .brand-card {{
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.18), rgba(234, 88, 12, 0.10));
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.75rem;
    }}
    .brand-title {{
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
    }}
    .brand-tagline {{
        font-size: 0.78rem;
        color: {muted_color};
        margin-top: 0.2rem;
    }}
    .nav-group-label {{
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: {muted_color};
        margin: 0.85rem 0 0.3rem 0.2rem;
    }}
    [data-testid="stSidebar"] .stButton > button {{
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
        border-radius: 10px !important;
        padding: 0.5rem 0.8rem !important;
        font-size: 0.88rem !important;
        transition: transform 0.18s ease, background 0.18s ease, box-shadow 0.18s ease !important;
        margin-bottom: 0.2rem !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background: {pill_bg} !important;
        color: {pill_text} !important;
        border: 1px solid transparent !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background: {pill_hover_bg} !important;
        border-color: rgba(239, 68, 68, 0.35) !important;
        transform: translateX(4px);
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #dc2626 0%, #ea580c 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-left: 4px solid #fde047 !important;
        box-shadow: 0 4px 14px rgba(220, 38, 38, 0.38) !important;
        font-weight: 600 !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] p {{
        color: #ffffff !important;
    }}
    .status-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 12px;
        padding: 0.8rem 0.9rem;
        margin-top: 0.75rem;
        font-size: 0.82rem;
    }}
    .status-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 0.35rem;
    }}
    .outreach-badge {{
        display: inline-block;
        background: linear-gradient(135deg, #dc2626, #ea580c);
        color: #ffffff !important;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
    }}
    .breadcrumb-bar {{
        background: {breadcrumb_bg};
        border: 1px solid {card_border};
        border-radius: 10px;
        padding: 0.45rem 0.85rem;
        margin-bottom: 0.85rem;
        font-size: 0.82rem;
        color: {muted_color};
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}
    .breadcrumb-current {{
        color: {text_color};
        font-weight: 600;
    }}
    .sidebar-footer {{
        font-size: 0.74rem;
        color: {muted_color};
        margin-top: 0.6rem;
        padding-top: 0.6rem;
        border-top: 1px solid {sidebar_border};
    }}
    .risk-badge {{
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
    }}
    .reason-card {{
        border: 1px solid {card_border};
        border-left: 5px solid #dc2626;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
        background-color: {reason_bg};
        color: {text_color};
    }}
    .action-card {{
        border: 1px solid {card_border};
        border-left: 5px solid #2563eb;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
        background-color: {action_bg};
        color: {text_color};
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


@st.cache_data
def get_scored_base(_df: pd.DataFrame, _bundle: dict) -> pd.DataFrame:
    return predict_bulk_dataframe(_df, _bundle)


@st.cache_resource
def get_bundle():
    return load_model_bundle(MODEL_BUNDLE_PATH)


@st.cache_data
def get_metadata():
    return load_model_metadata(METADATA_PATH)


@st.cache_data
def get_clean_data():
    return pd.read_csv(CLEAN_DATA_PATH)


def ensure_artifacts_ready() -> bool:
    if MODEL_BUNDLE_PATH.exists() and METADATA_PATH.exists() and CLEAN_DATA_PATH.exists():
        return True

    st.warning("Trained model artifacts were not found yet. Click below to run the training pipeline.")
    if st.button("Train Models & Prepare Dashboard", type="primary"):
        with st.spinner("Downloading data, training 4 tuned models with SMOTE, and computing SHAP..."):
            run_training_pipeline()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    return False


def render_gauge(prob: float, title: str = "Churn Probability") -> go.Figure:
    risk = classify_risk(prob)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": risk["color"]},
                "steps": [
                    {"range": [0, 35], "color": "#dcfce7"},
                    {"range": [35, 65], "color": "#fef3c7"},
                    {"range": [65, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.75,
                    "value": round(prob * 100, 1),
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def page_home(df: pd.DataFrame, metadata: dict, bundle: dict) -> None:
    st.title("Customer Churn Prediction & Retention Hub")
    st.caption(
        f"Active winning model: **{metadata['best_model_name']}** | "
        f"Data source: `{metadata['data_source']}` | "
        f"Records analyzed: **{len(df):,}**"
    )

    kpis = compute_business_kpis(df)
    scored_df = predict_bulk_dataframe(df, bundle)
    high_risk_count = int((scored_df["Risk_Level"] == "High").sum())
    predicted_rev_at_risk = float(scored_df["Expected_Revenue_At_Risk"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{kpis['total_customers']:,}")
    c2.metric("Historical Churn Rate", f"{kpis['churn_rate'] * 100:.1f}%", f"{kpis['churn_count']:,} churned")
    c3.metric("Annual Revenue at Risk", f"${predicted_rev_at_risk:,.0f}", f"${kpis['monthly_revenue_at_risk']:,.0f}/mo historical")
    c4.metric("High-Risk Customers (>65%)", f"{high_risk_count:,}", f"{high_risk_count / len(df) * 100:.1f}% of base")

    st.divider()
    left, right = st.columns([1.15, 1])

    with left:
        st.subheader("Top Global Churn Drivers (SHAP Importance)")
        shap_df = pd.DataFrame(metadata["global_shap_importance"]).head(10).sort_values("mean_abs_shap")
        fig_shap = px.bar(
            shap_df,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale="Reds",
            labels={"mean_abs_shap": "Mean |SHAP| Impact", "feature": "Feature"},
        )
        fig_shap.update_layout(height=370, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_shap, width="stretch")

    with right:
        st.subheader("Customer Base by Risk Tier")
        tier_counts = (
            scored_df["Risk_Level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk_Level", "Customers"]
        fig_tier = px.pie(
            tier_counts,
            names="Risk_Level",
            values="Customers",
            color="Risk_Level",
            color_discrete_map={"Low": "#16a34a", "Medium": "#d97706", "High": "#dc2626"},
            hole=0.45,
        )
        fig_tier.update_layout(height=370)
        st.plotly_chart(fig_tier, width="stretch")

    st.subheader("Model Performance Snapshot")
    best_metrics = metadata["model_results"][metadata["best_model_name"]]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC", f"{best_metrics['roc_auc']:.3f}")
    m2.metric("Recall (Churn)", f"{best_metrics['recall']:.3f}")
    m3.metric("Precision (Churn)", f"{best_metrics['precision']:.3f}")
    m4.metric("F1 Score", f"{best_metrics['f1']:.3f}")


def page_insights(df: pd.DataFrame) -> None:
    st.title("Data Insights & Exploratory Analysis")

    with st.expander("Filter Customer Cohort", expanded=True):
        f1, f2, f3 = st.columns(3)
        contracts = f1.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
        internet = f2.multiselect("Internet Service", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))
        payments = f3.multiselect("Payment Method", sorted(df["PaymentMethod"].unique()), default=sorted(df["PaymentMethod"].unique()))

    filtered = df[
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet)
        & df["PaymentMethod"].isin(payments)
    ].copy()

    if filtered.empty:
        st.info("No records match the selected filters.")
        return

    filtered["Churn_Flag"] = (filtered["Churn"] == "Yes").astype(int)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        contract_df = filtered.groupby("Contract", as_index=False)["Churn_Flag"].mean()
        contract_df["Churn Rate (%)"] = (contract_df["Churn_Flag"] * 100).round(1)
        fig1 = px.bar(
            contract_df,
            x="Contract",
            y="Churn Rate (%)",
            color="Churn Rate (%)",
            color_continuous_scale="OrRd",
            title="Churn Rate by Contract Type",
            text="Churn Rate (%)",
        )
        fig1.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig1, width="stretch")

    with r1c2:
        fig2 = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            barmode="overlay",
            nbins=24,
            color_discrete_map={"No": "#2563eb", "Yes": "#dc2626"},
            title="Tenure Distribution by Churn Status",
            labels={"tenure": "Tenure (Months)"},
        )
        st.plotly_chart(fig2, width="stretch")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig3 = px.box(
            filtered,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": "#2563eb", "Yes": "#dc2626"},
            title="Monthly Charges Distribution by Churn",
        )
        st.plotly_chart(fig3, width="stretch")

    with r2c2:
        pay_df = filtered.groupby("PaymentMethod", as_index=False)["Churn_Flag"].mean()
        pay_df["Churn Rate (%)"] = (pay_df["Churn_Flag"] * 100).round(1)
        fig4 = px.bar(
            pay_df.sort_values("Churn Rate (%)"),
            x="Churn Rate (%)",
            y="PaymentMethod",
            orientation="h",
            color="Churn Rate (%)",
            color_continuous_scale="Reds",
            title="Churn Rate by Payment Method",
            text="Churn Rate (%)",
        )
        fig4.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig4, width="stretch")


def _default_customer_preset(preset_name: str) -> dict:
    if preset_name == "High-Risk Profile":
        return {
            "gender": "Female",
            "SeniorCitizen": "No",
            "Partner": "No",
            "Dependents": "No",
            "tenure": 3,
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
            "MonthlyCharges": 94.5,
            "TotalCharges": 283.5,
        }
    return {
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 48,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 64.0,
        "TotalCharges": 3072.0,
    }


def page_single_and_simulator(bundle: dict) -> None:
    st.title("Single Customer Prediction & What-If Retention Simulator")

    preset_col1, preset_col2, _ = st.columns([1, 1, 2])
    if "single_preset" not in st.session_state:
        st.session_state.single_preset = _default_customer_preset("High-Risk Profile")
    if preset_col1.button("Load High-Risk Example"):
        st.session_state.single_preset = _default_customer_preset("High-Risk Profile")
    if preset_col2.button("Load Loyal Customer Example"):
        st.session_state.single_preset = _default_customer_preset("Loyal Customer")

    p = st.session_state.single_preset

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Personal Profile**")
            gender = st.selectbox("Gender", ["Female", "Male"], index=0 if p["gender"] == "Female" else 1)
            senior = st.selectbox("Senior Citizen", ["No", "Yes"], index=0 if p["SeniorCitizen"] == "No" else 1)
            partner = st.selectbox("Partner", ["Yes", "No"], index=0 if p["Partner"] == "Yes" else 1)
            dependents = st.selectbox("Dependents", ["Yes", "No"], index=0 if p["Dependents"] == "Yes" else 1)
            tenure = st.slider("Tenure (months)", 0, 72, int(p["tenure"]))

        with c2:
            st.markdown("**Services**")
            phone = st.selectbox("Phone Service", ["Yes", "No"], index=0 if p["PhoneService"] == "Yes" else 1)
            multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], index=["No", "Yes", "No phone service"].index(p["MultipleLines"]))
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(p["InternetService"]))
            security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(p["OnlineSecurity"]))
            backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(p["OnlineBackup"]))
            device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(p["DeviceProtection"]))

        with c3:
            st.markdown("**Support, Billing & Contract**")
            tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(p["TechSupport"]))
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(p["StreamingTV"]))
            movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(p["StreamingMovies"]))
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(p["Contract"]))
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if p["PaperlessBilling"] == "Yes" else 1)
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                index=[
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ].index(p["PaymentMethod"]),
            )
            monthly = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=float(p["MonthlyCharges"]), step=0.5)
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=12000.0, value=float(monthly * max(tenure, 1)), step=10.0)

        st.form_submit_button("Predict Churn Risk", type="primary")

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multi,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    result = predict_single_customer(customer, bundle, top_k_reasons=3)
    prob = result["churn_probability"]
    risk = result["risk"]

    st.divider()
    g_col, info_col = st.columns([1, 1.4])
    with g_col:
        st.plotly_chart(render_gauge(prob, "Baseline Churn Risk"), width="stretch")
    with info_col:
        st.markdown(
            f"<span class='risk-badge' style='background:{risk['bg_color']};color:{risk['color']}'>{risk['badge']}</span>",
            unsafe_allow_html=True,
        )
        st.metric("Predicted Churn Probability", f"{prob * 100:.1f}%")
        st.metric("Expected Annual Revenue at Risk", f"${result['annual_revenue_at_risk']:,.2f}")

        impacts_df = pd.DataFrame(
            [{"Feature": k, "SHAP Impact": v} for k, v in result["feature_impacts"].items()]
        ).sort_values("SHAP Impact")
        fig_imp = px.bar(
            impacts_df,
            x="SHAP Impact",
            y="Feature",
            orientation="h",
            color=impacts_df["SHAP Impact"] > 0,
            color_discrete_map={True: "#dc2626", False: "#16a34a"},
            title="Top SHAP Drivers for This Customer",
        )
        fig_imp.update_layout(height=250, showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_imp, width="stretch")

    # Reason Cards + Matched Retention Suggestions
    st.subheader("Why This Customer May Leave & Recommended Retention Actions")
    rc1, rc2 = st.columns(2)
    for idx, card in enumerate(result["reason_action_cards"], start=1):
        with rc1:
            st.markdown(
                f"<div class='reason-card'><strong>Reason #{idx}: {card.reason_title}</strong><br/>"
                f"<small>{card.reason_detail}</small><br/>"
                f"<code>SHAP contribution: {card.impact_score:+.3f}</code></div>",
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(
                f"<div class='action-card'><strong>Offer #{idx}: {card.action_title}</strong><br/>"
                f"<small>{card.action_detail}</small><br/>"
                f"<b>Expected impact:</b> {card.estimated_save_lift}</div>",
                unsafe_allow_html=True,
            )

    # What-If Simulator
    st.divider()
    st.subheader("What-If Retention Simulator")
    st.caption("Adjust the customer's plan, add-ons, or billing settings below to simulate the new churn risk.")

    s1, s2, s3, s4, s5 = st.columns(5)
    sim_contract = s1.selectbox("New Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(contract), key="sim_contract")
    sim_tech = s2.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(tech), key="sim_tech")
    sim_sec = s3.selectbox("Online Security", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(security), key="sim_sec")
    sim_pay = s4.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(payment),
        key="sim_pay",
    )
    sim_monthly = s5.slider("New Monthly ($)", 18.0, 140.0, float(monthly), 1.0, key="sim_monthly")

    sim_customer = {
        **customer,
        "Contract": sim_contract,
        "TechSupport": sim_tech,
        "OnlineSecurity": sim_sec,
        "PaymentMethod": sim_pay,
        "MonthlyCharges": sim_monthly,
    }
    sim_result = predict_single_customer(sim_customer, bundle, top_k_reasons=2)
    sim_prob = sim_result["churn_probability"]
    sim_risk = sim_result["risk"]
    delta_pp = (sim_prob - prob) * 100.0

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Baseline Risk", f"{prob * 100:.1f}%", risk["level"])
    sc2.metric("Simulated New Risk", f"{sim_prob * 100:.1f}%", f"{delta_pp:+.1f} percentage points", delta_color="inverse")
    sc3.metric(
        "Annual Revenue Saved",
        f"${max(0.0, result['annual_revenue_at_risk'] - sim_result['annual_revenue_at_risk']):,.2f}",
        f"New Tier: {sim_risk['level']}",
    )


def page_bulk_prediction(df: pd.DataFrame, bundle: dict) -> None:
    st.title("Bulk Customer Churn Scoring")
    st.write("Upload a customer CSV file to score churn probability, risk tiers, revenue at risk, and retention offers.")

    sample_cols = ["customerID", *get_expected_raw_columns()]
    template_df = df[[c for c in sample_cols if c in df.columns]].head(25)
    st.download_button(
        "Download Sample CSV Template (25 rows)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="telco_sample_customers.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is not None:
        input_df = pd.read_csv(uploaded)
        scored = predict_bulk_dataframe(input_df, bundle)

        c1, c2, c3 = st.columns(3)
        c1.metric("Uploaded Rows", f"{len(scored):,}")
        c2.metric("High-Risk Customers", f"{int((scored['Risk_Level'] == 'High').sum()):,}")
        c3.metric("Total Expected Revenue at Risk", f"${scored['Expected_Revenue_At_Risk'].sum():,.2f}")

        st.dataframe(
            scored[
                [
                    "customerID",
                    "Contract",
                    "tenure",
                    "MonthlyCharges",
                    "Churn_Risk_%",
                    "Risk_Level",
                    "Expected_Revenue_At_Risk",
                    "Recommended_Action",
                ]
            ].sort_values("Churn_Risk_%", ascending=False),
            width="stretch",
        )

        st.download_button(
            "Download Scored Results CSV",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="churn_predictions_scored.csv",
            mime="text/csv",
            type="primary",
        )


def page_model_comparison(metadata: dict) -> None:
    st.title("Model Comparison & Evaluation")
    results = metadata["model_results"]
    best_name = metadata["best_model_name"]

    rows = []
    for name, m in results.items():
        rows.append(
            {
                "Model": f"⭐ {name}" if name == best_name else name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1"],
                "ROC-AUC": m["roc_auc"],
                "CV ROC-AUC": m["cv_roc_auc"],
                "Best Params": str(m["best_params"]),
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        melted = comp_df.melt(
            id_vars=["Model"],
            value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Test-Set Metrics Across Tuned Models",
            range_y=[0, 1],
        )
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        fig_roc = go.Figure()
        for name, m in results.items():
            curve = m["roc_curve"]
            fig_roc.add_trace(
                go.Scatter(
                    x=curve["fpr"],
                    y=curve["tpr"],
                    mode="lines",
                    name=f"{name} (AUC={m['roc_auc']:.3f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Random Baseline",
            )
        )
        fig_roc.update_layout(
            title="ROC Curves Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(fig_roc, width="stretch")

    st.subheader("Confusion Matrix Inspector")
    selected_model = st.selectbox("Select Model", list(results.keys()), index=list(results.keys()).index(best_name))
    cm = results[selected_model]["confusion_matrix"]
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted: Stay", "Predicted: Churn"],
        y=["Actual: Stay", "Actual: Churn"],
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {selected_model}",
    )
    st.plotly_chart(fig_cm, width="content")


def page_priority_list(df: pd.DataFrame, bundle: dict) -> None:
    st.title("Retention Priority List (High-Risk, High-Value First)")
    st.caption("Ranked by Expected Annual Revenue at Risk (`Annual Value × Churn Probability`).")

    scored = predict_bulk_dataframe(df, bundle)
    if "Churn" in scored.columns:
        # Focus action list on current active customers (Churn == 'No') if known
        show_active_only = st.checkbox("Show only active (not yet churned) customers", value=True)
        if show_active_only:
            scored = scored[scored["Churn"] == "No"].copy()

    f1, f2, f3 = st.columns(3)
    selected_tiers = f1.multiselect("Risk Levels", ["High", "Medium", "Low"], default=["High", "Medium"])
    min_monthly = f2.slider("Minimum Monthly Charges ($)", 0.0, 120.0, 50.0, 5.0)
    top_n = f3.slider("Top Customers to Display", 10, 500, 50, 10)

    priority_df = (
        scored[scored["Risk_Level"].isin(selected_tiers) & (scored["MonthlyCharges"] >= min_monthly)]
        .sort_values(["Expected_Revenue_At_Risk", "Churn_Probability"], ascending=False)
        .head(top_n)
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Prioritized Customers", f"{len(priority_df):,}")
    k2.metric("Annual Value Protected", f"${priority_df['Expected_Revenue_At_Risk'].sum():,.0f}")
    k3.metric("Avg Churn Probability", f"{priority_df['Churn_Risk_%'].mean():.1f}%" if len(priority_df) else "0.0%")

    display_cols = [
        "customerID",
        "Risk_Level",
        "Churn_Risk_%",
        "MonthlyCharges",
        "Annual_Value",
        "Expected_Revenue_At_Risk",
        "Contract",
        "tenure",
        "TechSupport",
        "PaymentMethod",
        "Recommended_Action",
    ]
    st.dataframe(priority_df[display_cols], width="stretch", hide_index=True)

    st.download_button(
        "Export Priority Outreach List (CSV)",
        data=priority_df[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="retention_priority_list.csv",
        mime="text/csv",
        type="primary",
    )


def render_sidebar_and_breadcrumb(metadata: dict, scored_df: pd.DataFrame) -> str:
    """Render grouped glass sidebar, live status card, theme toggle, and breadcrumb bar."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home Dashboard"
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True

    active_mask = scored_df["Risk_Level"] == "High"
    if "Churn" in scored_df.columns:
        active_mask = active_mask & (scored_df["Churn"] == "No")
    action_needed_count = int(active_mask.sum())

    with st.sidebar:
        st.markdown(
            "<div class='brand-card'>"
            "<div class='brand-title'>🛡️ Retention Hub</div>"
            "<div class='brand-tagline'>Retention Hub: keep every customer.</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        for group_name, items in NAV_GROUPS:
            st.markdown(f"<div class='nav-group-label'>{group_name}</div>", unsafe_allow_html=True)
            for page_name, icon in items:
                label = f"{icon} {page_name}"
                if page_name == "Priority Outreach List":
                    label = f"{icon} Priority Outreach  ({action_needed_count:,})"
                btn_type = "primary" if st.session_state.active_page == page_name else "secondary"
                if st.button(label, key=f"nav_{page_name}", type=btn_type, width="stretch"):
                    st.session_state.active_page = page_name
                    st.rerun()

        best_model = metadata["best_model_name"]
        best_auc = metadata["model_results"][best_model]["roc_auc"]
        st.markdown(
            f"<div class='status-card'>"
            f"<div><strong>Live Model Status</strong></div>"
            f"<div class='status-row'><span>Active Model</span><span><strong>{best_model}</strong> (AUC {best_auc:.3f})</span></div>"
            f"<div class='status-row'><span>Needs Action</span><span class='outreach-badge'>{action_needed_count:,} High-Risk</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.write("")
        st.toggle("Dark Mode", key="dark_mode")

        st.markdown(
            "<div class='sidebar-footer'>"
            "<strong>Retention Hub</strong> • v1.0.0<br/>"
            "By Nallampalli Adarsh Reddy<br/>"
            "<a href='https://github.com/Adarsh0531/Customer-Churn-Predicton' target='_blank'>GitHub Repository ↗</a>"
            "</div>",
            unsafe_allow_html=True,
        )

    inject_theme_css(st.session_state.dark_mode)

    current_page = st.session_state.active_page
    current_group = next(
        (grp for grp, items in NAV_GROUPS if any(p == current_page for p, _ in items)),
        "Analyze",
    )
    st.markdown(
        f"<div class='breadcrumb-bar'>"
        f"<span>Retention Hub &nbsp;/&nbsp; {current_group} &nbsp;/&nbsp; <span class='breadcrumb-current'>{current_page}</span></span>"
        f"<span class='outreach-badge'>📞 {action_needed_count:,} Priority Alerts</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    return current_page


def main() -> None:
    if not ensure_artifacts_ready():
        inject_theme_css(True)
        return

    df = get_clean_data()
    metadata = get_metadata()
    bundle = get_bundle()
    scored_df = get_scored_base(df, bundle)

    page = render_sidebar_and_breadcrumb(metadata, scored_df)

    if page == "Home Dashboard":
        page_home(df, metadata, bundle)
    elif page == "Data Insights":
        page_insights(df)
    elif page == "Single Prediction & What-If":
        page_single_and_simulator(bundle)
    elif page == "Bulk Prediction":
        page_bulk_prediction(df, bundle)
    elif page == "Model Comparison":
        page_model_comparison(metadata)
    elif page == "Priority Outreach List":
        page_priority_list(df, bundle)


if __name__ == "__main__":
    main()
