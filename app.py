import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="centered"
)


# --------------------------------------------------
# Load trained model and scaler
# --------------------------------------------------

@st.cache_resource
def load_models():
    kmeans = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")

    return kmeans, scaler


kmeans, scaler = load_models()


# --------------------------------------------------
# Segment information
# --------------------------------------------------

segment_names = {
    0: "Premium Customer",
    1: "Budget / Recent Customer",
    2: "High-Value Low-Engagement Customer",
    3: "At-Risk Customer"
}


segment_descriptions = {
    0: """
    This customer has high income, high spending, frequent purchases,
    and strong campaign engagement.

    **Recommended strategy:**
    - Offer premium products
    - Provide loyalty rewards
    - Give early access to new products
    """,

    1: """
    This customer has relatively lower income and spending but has
    purchased recently.

    **Recommended strategy:**
    - Offer affordable products
    - Use discounts and promotions
    - Encourage repeat purchases
    """,

    2: """
    This customer has relatively high income and spending but low
    campaign engagement.

    **Recommended strategy:**
    - Use personalized campaigns
    - Investigate why previous campaigns were ineffective
    - Offer targeted promotions
    """,

    3: """
    This customer has high recency and relatively low spending,
    indicating lower recent engagement.

    **Recommended strategy:**
    - Send re-engagement campaigns
    - Offer limited-time discounts
    - Provide incentives to return
    """
}


# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("👥Customer Segmentation")

st.write(
    "Enter a customer's information below and the machine learning "
    "model will identify the most suitable customer segment."
)


# --------------------------------------------------
# Customer Information
# --------------------------------------------------

st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40,
        step=1
    )

    income = st.number_input(
        "Income",
        min_value=0.0,
        value=50000.0,
        step=1000.0
    )

    recency = st.number_input(
        "Days Since Last Purchase",
        min_value=0,
        value=30,
        step=1
    )

    web_visits = st.number_input(
        "Web Visits per Month",
        min_value=0,
        value=5,
        step=1
    )


with col2:

    total_spending = st.number_input(
        "Total Spending",
        min_value=0.0,
        value=500.0,
        step=50.0
    )

    total_purchases = st.number_input(
        "Total Purchases",
        min_value=0,
        value=10,
        step=1
    )

    campaigns_accepted = st.number_input(
        "Campaigns Accepted",
        min_value=0,
        max_value=5,
        value=0,
        step=1
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

st.divider()

if st.button("🔍 Predict Customer Segment", use_container_width=True):

    # Create dataframe with EXACT same feature order
    customer_data = pd.DataFrame({
        "Age": [age],
        "Income": [income],
        "Recency": [recency],
        "Total_Spending": [total_spending],
        "Total_Purchases": [total_purchases],
        "NumWebVisitsMonth": [web_visits],
        "Total_Campaigns_Accepted": [campaigns_accepted]
    })

    # Scale using the SAME scaler used during training
    customer_scaled = scaler.transform(customer_data)

    # Predict cluster
    segment = int(kmeans.predict(customer_scaled)[0])

    segment_name = segment_names.get(
        segment,
        f"Segment {segment}"
    )

    # --------------------------------------------------
    # Display result
    # --------------------------------------------------

    st.success(f"### 🎯 {segment_name}")

    st.write(
        f"The model classified this customer into **Segment {segment}**."
    )

    st.info(segment_descriptions.get(
        segment,
        "No description available for this segment."
    ))

    # --------------------------------------------------
    # Show entered data
    # --------------------------------------------------

    with st.expander("View Customer Data"):

        st.dataframe(
            customer_data,
            use_container_width=True
        )