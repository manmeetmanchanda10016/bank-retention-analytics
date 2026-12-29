import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Customer Engagement & Retention Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown(
    """
    <style>
    /* Main canvas background */
    .stApp {
        background-color: #f4f6fb;
        color: #111827;
    }

    /* Extra top padding so hero banner is never clipped under Deploy bar */
    .block-container {
        padding-top: 3.2rem;
        padding-bottom: 2rem;
    }

    /* Keep Streamlit top header light & clean */
    header[data-testid="stHeader"] {
        background-color: #f4f6fb;
    }

    /* Dark slate sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        color: #e5e7eb;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #e5e7eb !important;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        letter-spacing: 0.04em;
    }

    /* Hero header banner */
    .hero-banner {
        background: linear-gradient(135deg, #2e3a8c 0%, #4f46e5 55%, #3b82f6 100%);
        padding: 1.4rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.22);
    }
    .hero-banner h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: rgba(255, 255, 255, 0.9) !important;
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
    }

    /* KPI metric cards */
    .kpi-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 10px rgba(17, 24, 39, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #4b5563;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #6b7280;
        margin-top: 0.25rem;
    }

    /* Chart titles */
    .chart-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #111827 !important;
        margin-bottom: 0.4rem;
    }

    /* Crisp dark text on tabs */
    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] div,
    button[data-baseweb="tab"] span {
        color: #374151 !important;
        font-weight: 600 !important;
        font-size: 0.94rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[data-baseweb="tab"][aria-selected="true"] div,
    button[data-baseweb="tab"][aria-selected="true"] span {
        color: #4f46e5 !important;
    }

    /* Crisp white cards for bordered containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Helper for readable Plotly layout ---
def apply_clean_layout(fig, height=310, horizontal=False, max_val=None):
    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#111827", size=13),
        margin=dict(l=10, r=35, t=12, b=12),
        height=height,
        xaxis=dict(
            title="",
            tickfont=dict(color="#374151", size=12),
            gridcolor="#e5e7eb",
            range=[0, max_val * 1.22] if (horizontal and max_val) else None,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color="#111827", size=12),
            gridcolor="#e5e7eb",
            range=[0, max_val * 1.22] if (not horizontal and max_val) else None,
        ),
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color="#111827", size=12),
        cliponaxis=False,
    )
    return fig


# --- Load Data & Model ---
@st.cache_data
def load_data():
    return pd.read_csv("european_bank_enriched.csv")


@st.cache_resource
def load_model():
    return joblib.load("best_churn_model.pkl")


df = load_data()
model = load_model()


# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("## 🏦 BANK ANALYTICS")
    st.caption("FILTER CONTROLS")
    st.markdown("---")

    geo_filter = st.multiselect(
        "Geography",
        options=sorted(df["Geography"].unique()),
        default=sorted(df["Geography"].unique()),
    )

    engagement_filter = st.multiselect(
        "Engagement Profile",
        options=sorted(df["EngagementProfile"].unique()),
        default=sorted(df["EngagementProfile"].unique()),
    )

    active_filter = st.radio(
        "Active Member Status",
        options=["All", "Active Only", "Inactive Only"],
    )

    prod_range = st.slider(
        "Number of Products",
        min_value=int(df["NumOfProducts"].min()),
        max_value=int(df["NumOfProducts"].max()),
        value=(int(df["NumOfProducts"].min()), int(df["NumOfProducts"].max())),
    )

    min_balance = st.slider(
        "Minimum Balance ($)",
        min_value=0.0,
        max_value=float(df["Balance"].max()),
        value=0.0,
        step=5000.0,
    )

    min_salary = st.slider(
        "Minimum Estimated Salary ($)",
        min_value=0.0,
        max_value=float(df["EstimatedSalary"].max()),
        value=0.0,
        step=5000.0,
    )

    st.markdown("---")
    st.caption("Model: Tuned XGBoost (ROC-AUC 0.8716)")


# --- Apply Filters ---
filtered = df[
    df["Geography"].isin(geo_filter)
    & df["EngagementProfile"].isin(engagement_filter)
    & df["NumOfProducts"].between(prod_range[0], prod_range[1])
    & (df["Balance"] >= min_balance)
    & (df["EstimatedSalary"] >= min_salary)
].copy()

if active_filter == "Active Only":
    filtered = filtered[filtered["IsActiveMember"] == 1]
elif active_filter == "Inactive Only":
    filtered = filtered[filtered["IsActiveMember"] == 0]


# --- Header Banner ---
st.markdown(
    """
    <div class="hero-banner">
        <h1>Customer Engagement &amp; Retention Analytics</h1>
        <p>Retention Strategy Dashboard powered by Behavioral KPIs &amp; Tuned XGBoost Model</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- Top 5 KPI Cards ---
total_cust = len(filtered)
churn_rate = filtered["Exited"].mean() * 100 if total_cust else 0.0
active_churn = filtered.loc[filtered["IsActiveMember"] == 1, "Exited"].mean()
inactive_churn = filtered.loc[filtered["IsActiveMember"] == 0, "Exited"].mean()
eng_ratio = (
    round(inactive_churn / active_churn, 2)
    if pd.notna(active_churn) and active_churn > 0 and pd.notna(inactive_churn)
    else np.nan
)
high_bal_cutoff = df["Balance"].quantile(0.75)
hb_subset = filtered[filtered["Balance"] >= high_bal_cutoff]
hb_disengaged = (
    (hb_subset["IsActiveMember"] == 0).mean() * 100 if len(hb_subset) else 0.0
)
avg_rsi = filtered["RelationshipStrengthIndex"].mean() if total_cust else 0.0

k1, k2, k3, k4, k5 = st.columns(5)


def render_kpi(col, label, value, sub):
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


render_kpi(k1, "Customers in View", f"{total_cust:,}", "Filtered customer base")
render_kpi(k2, "Overall Churn Rate", f"{churn_rate:.2f}%", "Exited customers")
render_kpi(
    k3,
    "Engagement Retention Ratio",
    f"{eng_ratio:.2f}x" if pd.notna(eng_ratio) else "N/A",
    "Inactive vs. Active churn",
)
render_kpi(k4, "High-Bal Disengaged", f"{hb_disengaged:.1f}%", "Top-quartile balance")
render_kpi(k5, "Avg Relationship Strength", f"{avg_rsi:.1f}", "Out of 100 (RSI)")

st.write("")


# --- Helper for styling Risk Tier cells ---
def style_risk_tier(val):
    if val == "High":
        return "background-color: #fee2e2; color: #b91c1c; font-weight: 700;"
    elif val == "Medium":
        return "background-color: #fef3c7; color: #b45309; font-weight: 700;"
    elif val == "Low":
        return "background-color: #dcfce7; color: #15803d; font-weight: 700;"
    return ""


# --- 4 Required Core Modules as Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Overview",
        "📦 Product Utilization",
        "🚨 At-Risk Detector",
        "🤖 Live Predictor",
    ]
)

# Tab 1: Engagement vs. Churn Overview
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Churn Rate by Engagement Profile</div>', unsafe_allow_html=True)
            prof_df = (
                filtered.groupby("EngagementProfile", as_index=False)
                .agg(Customers=("CustomerId", "count"), ChurnRate=("Exited", "mean"))
            )
            prof_df["ChurnRate (%)"] = (prof_df["ChurnRate"] * 100).round(1)
            prof_df = prof_df.sort_values("ChurnRate (%)", ascending=True)

            fig1 = px.bar(
                prof_df,
                x="ChurnRate (%)",
                y="EngagementProfile",
                orientation="h",
                text=prof_df["ChurnRate (%)"].apply(lambda v: f"{v:.1f}%"),
                color="ChurnRate (%)",
                color_continuous_scale=["#fca5a5", "#f87171", "#dc2626"],
            )
            max_p = prof_df["ChurnRate (%)"].max() if len(prof_df) else 50
            apply_clean_layout(fig1, height=310, horizontal=True, max_val=max_p)
            st.plotly_chart(fig1, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Churn Rate by Geography</div>', unsafe_allow_html=True)
            geo_df = (
                filtered.groupby("Geography", as_index=False)
                .agg(ChurnRate=("Exited", "mean"), Customers=("CustomerId", "count"))
            )
            geo_df["ChurnRate (%)"] = (geo_df["ChurnRate"] * 100).round(1)
            geo_df = geo_df.sort_values("ChurnRate (%)", ascending=True)

            fig2 = px.bar(
                geo_df,
                x="ChurnRate (%)",
                y="Geography",
                orientation="h",
                text=geo_df["ChurnRate (%)"].apply(lambda v: f"{v:.1f}%"),
                color="ChurnRate (%)",
                color_continuous_scale=["#7dd3fc", "#0284c7"],
            )
            max_g = geo_df["ChurnRate (%)"].max() if len(geo_df) else 50
            apply_clean_layout(fig2, height=310, horizontal=True, max_val=max_g)
            st.plotly_chart(fig2, use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="chart-title">Top Flagged High-Value At-Risk Customers</div>', unsafe_allow_html=True)
        preview_cols = [
            "CustomerId", "Surname", "Geography", "Balance",
            "RelationshipStrengthIndex", "ChurnProbability", "RiskTier",
        ]
        preview_df = (
            filtered[filtered["IsActiveMember"] == 0]
            .sort_values("ChurnProbability", ascending=False)
            .head(8)[preview_cols]
            .copy()
        )
        preview_df["Balance"] = preview_df["Balance"].map(lambda x: f"${x:,.0f}")
        preview_df["ChurnProbability"] = preview_df["ChurnProbability"].map(lambda x: f"{x * 100:.1f}%")
        preview_df["RelationshipStrengthIndex"] = preview_df["RelationshipStrengthIndex"].round(0).astype(int)
        st.dataframe(
            preview_df.style.map(style_risk_tier, subset=["RiskTier"]),
            use_container_width=True,
            hide_index=True,
        )

# Tab 2: Product Utilization Impact
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Churn Rate by Number of Products</div>', unsafe_allow_html=True)
            prod_df = (
                filtered.groupby("NumOfProducts", as_index=False)
                .agg(Customers=("CustomerId", "count"), ChurnRate=("Exited", "mean"))
            )
            prod_df["ChurnRate (%)"] = (prod_df["ChurnRate"] * 100).round(1)
            fig3 = px.bar(
                prod_df,
                x="NumOfProducts",
                y="ChurnRate (%)",
                text=prod_df["ChurnRate (%)"].apply(lambda v: f"{v:.1f}%"),
                color="ChurnRate (%)",
                color_continuous_scale="OrRd",
            )
            max_pr = prod_df["ChurnRate (%)"].max() if len(prod_df) else 100
            apply_clean_layout(fig3, height=340, horizontal=False, max_val=max_pr)
            st.plotly_chart(fig3, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Credit Card Ownership vs. Churn Rate</div>', unsafe_allow_html=True)
            card_df = (
                filtered.groupby("HasCrCard", as_index=False)
                .agg(ChurnRate=("Exited", "mean"), Customers=("CustomerId", "count"))
            )
            card_df["Credit Card"] = card_df["HasCrCard"].map({0: "No Card", 1: "Has Card"})
            card_df["ChurnRate (%)"] = (card_df["ChurnRate"] * 100).round(1)
            fig4 = px.bar(
                card_df,
                x="Credit Card",
                y="ChurnRate (%)",
                text=card_df["ChurnRate (%)"].apply(lambda v: f"{v:.1f}%"),
                color="Credit Card",
                color_discrete_sequence=["#6366f1", "#06b6d4"],
            )
            max_c = card_df["ChurnRate (%)"].max() if len(card_df) else 50
            apply_clean_layout(fig4, height=340, horizontal=False, max_val=max_c)
            fig4.update_layout(showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)

# Tab 3: High-Value Disengaged Customer Detector
with tab3:
    with st.container(border=True):
        st.subheader("High-Value Disengaged Customer Detector")
        col_a, col_b = st.columns(2)
        bal_thresh = col_a.number_input(
            "High-Balance Threshold ($)",
            min_value=0.0,
            max_value=float(df["Balance"].max()),
            value=float(round(high_bal_cutoff, 2)),
            step=5000.0,
        )
        prob_thresh = col_b.slider(
            "Minimum Predicted Churn Probability",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
        )

        at_risk = filtered[
            (filtered["Balance"] >= bal_thresh)
            & (filtered["IsActiveMember"] == 0)
            & (filtered["ChurnProbability"] >= prob_thresh)
        ].sort_values("ChurnProbability", ascending=False)

        st.write(f"Flagged **{len(at_risk):,}** inactive high-value customers above the threshold.")

        display_cols = [
            "CustomerId", "Surname", "Geography", "Age", "Balance",
            "EstimatedSalary", "NumOfProducts", "RelationshipStrengthIndex",
            "ChurnProbability", "RiskTier",
        ]
        styled_at_risk = at_risk[display_cols].copy()
        styled_at_risk["Balance"] = styled_at_risk["Balance"].map(lambda x: f"${x:,.0f}")
        styled_at_risk["EstimatedSalary"] = styled_at_risk["EstimatedSalary"].map(lambda x: f"${x:,.0f}")
        styled_at_risk["ChurnProbability"] = styled_at_risk["ChurnProbability"].map(lambda x: f"{x * 100:.1f}%")
        styled_at_risk["RelationshipStrengthIndex"] = styled_at_risk["RelationshipStrengthIndex"].round(1)

        st.dataframe(
            styled_at_risk.style.map(style_risk_tier, subset=["RiskTier"]),
            use_container_width=True,
            hide_index=True,
            height=380,
        )

        csv_export = at_risk[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download At-Risk List (CSV)",
            data=csv_export,
            file_name="at_risk_high_value_customers.csv",
            mime="text/csv",
        )

# Tab 4: Retention Strength Scoring & Live ML Predictor
with tab4:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Relationship Strength Index Distribution</div>', unsafe_allow_html=True)
            fig5 = px.histogram(
                filtered,
                x="RelationshipStrengthIndex",
                color=filtered["Exited"].map({0: "Retained", 1: "Churned"}),
                barmode="overlay",
                nbins=25,
                color_discrete_map={"Retained": "#0ea5e9", "Churned": "#ef4444"},
                labels={"color": "Status"},
            )
            fig5.update_layout(
                template="plotly_white",
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
                font=dict(color="#111827"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=300,
                legend=dict(font=dict(color="#111827")),
            )
            st.plotly_chart(fig5, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Predicted Churn Risk Tier Breakdown</div>', unsafe_allow_html=True)
            tier_df = filtered["RiskTier"].value_counts().reset_index()
            tier_df.columns = ["RiskTier", "Count"]
            fig6 = px.pie(
                tier_df,
                names="RiskTier",
                values="Count",
                hole=0.45,
                color="RiskTier",
                color_discrete_map={"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"},
            )
            fig6.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                font=dict(color="#111827"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=300,
                legend=dict(font=dict(color="#111827")),
            )
            st.plotly_chart(fig6, use_container_width=True)

    with st.container(border=True):
        st.subheader("Live Customer Churn Predictor (Tuned XGBoost)")
        with st.form("predict_form"):
            f1, f2, f3 = st.columns(3)
            credit_score = f1.number_input("Credit Score", 300, 900, 650)
            geography = f1.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = f1.selectbox("Gender", ["Male", "Female"])
            age = f1.number_input("Age", 18, 95, 42)

            tenure = f2.slider("Tenure (Years)", 0, 10, 5)
            balance = f2.number_input("Balance ($)", 0.0, 300000.0, 120000.0, step=1000.0)
            num_products = f2.selectbox("Number of Products", [1, 2, 3, 4], index=0)

            has_card = f3.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
            is_active = f3.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
            salary = f3.number_input("Estimated Salary ($)", 0.0, 250000.0, 100000.0, step=1000.0)

            submitted = st.form_submit_button("Predict Churn Risk", type="primary")

        if submitted:
            prod_score = {1: 0.4, 2: 1.0, 3: 0.2, 4: 0.0}[num_products]
            rsi = (
                (is_active * 0.40)
                + (prod_score * 0.30)
                + ((tenure / 10.0) * 0.20)
                + (has_card * 0.10)
            ) * 100

            input_row = pd.DataFrame([{
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_products,
                "HasCrCard": has_card,
                "IsActiveMember": is_active,
                "EstimatedSalary": salary,
                "IsZeroBalance": int(balance == 0),
                "BalanceToSalaryRatio": balance / (salary + 1),
                "TenureToAgeRatio": tenure / age,
                "RelationshipStrengthIndex": rsi,
            }])

            prob = float(model.predict_proba(input_row)[0, 1])
            tier = "High" if prob >= 0.65 else ("Medium" if prob >= 0.35 else "Low")

            m1, m2, m3 = st.columns(3)
            render_kpi(m1, "Predicted Churn Probability", f"{prob * 100:.1f}%", "XGBoost output")
            render_kpi(m2, "Risk Tier", tier, "Threshold: <35% / 35–65% / >65%")
            render_kpi(m3, "Relationship Strength Index", f"{rsi:.1f} / 100", "Composite engagement score")