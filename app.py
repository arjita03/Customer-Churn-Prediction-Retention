

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

FINAL_THRESHOLD = 0.60

st.title("📊 Customer Churn Prediction & Retention Dashboard")
st.caption(
    "A Data-Driven Approach to Customer Retention and Revenue Optimization"
)

# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "customer_churn_predictions.csv"
MODEL_PATH = PROJECT_DIR / "outputs" / "model_comparison.csv"
POLICY_PATH = PROJECT_DIR / "outputs" / "retention_policy_comparison.csv"
TARGET_PATH = PROJECT_DIR / "outputs" / "best_retention_target_list.csv"

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    customers = pd.read_csv(DATA_PATH)
    models = pd.read_csv(MODEL_PATH)
    policies = pd.read_csv(POLICY_PATH)
    targets = pd.read_csv(TARGET_PATH)

    return customers, models, policies, targets


try:
    customers, models, policies, targets = load_data()

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()

# --------------------------------------------------
# 4. DATA PREPARATION
# --------------------------------------------------

customers["Customer ID"] = customers["Customer ID"].astype(str)

numeric_columns = [
    "Churn_Probability",
    "Expected_Value_USD",
    "Expected_Spend_USD",
    "Churn"
]

for col in numeric_columns:
    if col in customers.columns:
        customers[col] = pd.to_numeric(
            customers[col],
            errors="coerce"
        )

customers = customers.dropna(
    subset=["Churn_Probability"]
)

# Classification using validation-selected threshold
customers["Predicted_Churn"] = (
    customers["Churn_Probability"] >= FINAL_THRESHOLD
).astype(int)

# --------------------------------------------------
# 5. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

country_options = sorted(
    customers["Primary_Country"].dropna().unique().tolist()
)

selected_countries = st.sidebar.multiselect(
    "Select Country",
    country_options,
    default=country_options
)

risk_level = st.sidebar.selectbox(
    "Churn Risk",
    ["All", "High Risk", "Medium Risk", "Low Risk"]
)

filtered = customers[
    customers["Primary_Country"].isin(selected_countries)
].copy()

if risk_level == "High Risk":

    filtered = filtered[
        filtered["Churn_Probability"] >= 0.70
    ]

elif risk_level == "Medium Risk":

    filtered = filtered[
        (filtered["Churn_Probability"] >= 0.40) &
        (filtered["Churn_Probability"] < 0.70)
    ]

elif risk_level == "Low Risk":

    filtered = filtered[
        filtered["Churn_Probability"] < 0.40
    ]

# --------------------------------------------------
# 6. EXECUTIVE OVERVIEW
# --------------------------------------------------

st.header("Executive Overview")

total_customers = len(filtered)

avg_churn = (
    filtered["Churn_Probability"].mean() * 100
    if total_customers > 0 else 0
)

actual_churn = (
    filtered["Churn"].mean() * 100
    if total_customers > 0 else 0
)

high_risk = (
    filtered["Churn_Probability"] >= 0.70
).sum()

predicted_churners = (
    filtered["Predicted_Churn"] == 1
).sum()

positive_ev = (
    filtered["Expected_Value_USD"] > 0
).sum()

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

c2.metric(
    "Actual Churn Rate",
    f"{actual_churn:.2f}%"
)

c3.metric(
    "Avg. Predicted Churn",
    f"{avg_churn:.2f}%"
)

c4.metric(
    "Predicted Churners",
    f"{predicted_churners:,}"
)

c5.metric(
    "Positive Retention Value",
    f"{positive_ev:,}"
)

st.caption(
    f"Classification threshold: {FINAL_THRESHOLD:.2f} | "
    f"High-risk segmentation threshold: 0.70"
)

st.divider()

# --------------------------------------------------
# 7. CHURN ANALYSIS
# --------------------------------------------------

st.header("Customer Churn Analysis")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Churn Probability Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        filtered["Churn_Probability"],
        bins=20,
        edgecolor="black"
    )

    ax.set_xlabel("Churn Probability")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Distribution of Churn Probability")

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.subheader("Customer Risk Segmentation")

    risk_counts = pd.Series({
        "High Risk": (
            filtered["Churn_Probability"] >= 0.70
        ).sum(),

        "Medium Risk": (
            (filtered["Churn_Probability"] >= 0.40) &
            (filtered["Churn_Probability"] < 0.70)
        ).sum(),

        "Low Risk": (
            filtered["Churn_Probability"] < 0.40
        ).sum()
    })

    fig, ax = plt.subplots(figsize=(7, 4))

    risk_counts.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Risk Categories")
    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig)
    plt.close(fig)

st.divider()

# --------------------------------------------------
# 8. MODEL PERFORMANCE
# --------------------------------------------------

st.header("Model Performance Comparison")

st.dataframe(
    models,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Gradient Boosting achieved the highest ROC-AUC and PR-AUC "
    "among the evaluated models on the final chronological test set. "
    "The classification threshold of 0.60 was selected using "
    "validation data."
)

st.write(
    "**Final test performance:** Accuracy: 70.25% | "
    "Churn precision: 65.00% | "
    "Churn recall: 87.16%"
)

calibration_path = (
    PROJECT_DIR / "outputs" / "calibration_comparison.png"
)

if calibration_path.exists():

    st.subheader("Model Calibration")
    st.image(
        str(calibration_path),
        use_container_width=True
    )

st.divider()

# --------------------------------------------------
# 9. RETENTION POLICY ANALYSIS
# --------------------------------------------------

st.header("Retention Strategy Performance")

st.dataframe(
    policies,
    use_container_width=True,
    hide_index=True
)

if "Expected_Net_Profit_USD" in policies.columns:

    fig, ax = plt.subplots(figsize=(9, 4))

    policies.plot(
        x="Policy",
        y="Expected_Net_Profit_USD",
        kind="bar",
        ax=ax,
        legend=False,
        edgecolor="black"
    )

    ax.set_ylabel("Expected Net Profit (USD)")
    ax.set_xlabel("Retention Policy")
    ax.set_title("Expected Net Profit by Retention Policy")
    ax.tick_params(axis="x", rotation=15)

    st.pyplot(fig)
    plt.close(fig)

st.divider()

# --------------------------------------------------
# 10. CUSTOMER RETENTION TARGET LIST
# --------------------------------------------------

st.header("Customer Retention Target List")

st.write(
    "Explore customer-level churn predictions and expected "
    "retention value to identify high-priority retention opportunities."
)

display_columns = [
    "Customer ID",
    "Primary_Country",
    "Recency_Days",
    "Frequency",
    "Churn_Probability",
    "Predicted_Churn",
    "Expected_Spend_USD",
    "Expected_Value_USD"
]

available_columns = [
    col for col in display_columns
    if col in filtered.columns
]

if "Expected_Value_USD" in available_columns:

    target_display = filtered[available_columns].sort_values(
        "Expected_Value_USD",
        ascending=False
    )

else:

    target_display = filtered[available_columns]

st.dataframe(
    target_display,
    use_container_width=True,
    hide_index=True
)

csv_data = target_display.to_csv(index=False)

st.download_button(
    "Download Customer List",
    data=csv_data,
    file_name="customer_retention_list.csv",
    mime="text/csv"
)

st.divider()

# --------------------------------------------------
# 11. BUSINESS RECOMMENDATION
# --------------------------------------------------

st.header("Business Recommendation")

if not policies.empty:

    best_policy = policies.sort_values(
        "Expected_Net_Profit_USD",
        ascending=False
    ).iloc[0]

    best_policy_name = best_policy["Policy"]

    customers_contacted = int(
        best_policy["Customers_Contacted"]
    )

    expected_profit = float(
        best_policy["Expected_Net_Profit_USD"]
    )

    expected_benefit = float(
        best_policy["Expected_Benefit_USD"]
    )

    budget_used = float(
        best_policy["Budget_Used_USD"]
    )

    st.write(
        f"The **{best_policy_name}** policy performed best "
        f"among the three evaluated strategies. "
        f"It targets {customers_contacted} customers using "
        f"a budget of ${budget_used:,.2f}, with an estimated "
        f"benefit of ${expected_benefit:,.2f} and expected "
        f"net profit of ${expected_profit:,.2f}."
    )

    st.write(
        "The business should prioritize customers with positive "
        "expected retention value, considering both their likelihood "
        "of churn and their expected spending, rather than relying "
        "only on how long ago they made their last purchase."
    )

st.caption(
    "Developed using Python, Pandas, Scikit-learn, "
    "Matplotlib and Streamlit."
)
