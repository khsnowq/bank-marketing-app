
import streamlit as st
import joblib
import pandas as pd
import altair as alt

from pathlib import Path
from preprocessing import preprocess_input
from demo_profiles import DEMO_PROFILES


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BankInsight | Term Deposit Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #102A43, #164E63);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 24px;
}

.hero-brand {
    color: #5EEAD4;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 34px;
    margin: 10px 0;
    padding: 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 15px;
    margin: 0;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-radius: 16px;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 18px;
    border-radius: 14px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 44px;
}

.result-card {
    background: #FFFFFF;
    padding: 26px;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    margin-top: 16px;
}

.result-label {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #64748B;
}

.result-yes {
    color: #047857;
    font-size: 28px;
    font-weight: 700;
    margin: 12px 0;
}

.result-no {
    color: #B45309;
    font-size: 28px;
    font-weight: 700;
    margin: 12px 0;
}

.result-description {
    color: #64748B;
    font-size: 14px;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding: 24px 0;
}

@media (max-width: 640px) {
    .hero {
        padding: 20px;
    }

    .hero h1 {
        font-size: 25px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
/* ==========================================
   WHITE CARDS
   ========================================== */

[class*="st-key-card_"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 0 3px 12px rgba(16, 42, 67, 0.05);
    box-sizing: border-box;
}

/* ==========================================
   MATERIAL ICONS
   ========================================== */

[data-testid="stHeading"] 
[data-testid="stIconMaterial"],

[data-testid="stHeadingWithActionElements"]
[data-testid="stIconMaterial"],

[data-testid="stHeading"] 
.material-symbols-rounded,

[data-testid="stHeadingWithActionElements"]
.material-symbols-rounded {
    color: #0D9488 !important;
    margin-right: 6px;
}

/* Sidebar brand icon */

[data-testid="stSidebar"] 
[data-testid="stIconMaterial"] {
    color: #0D9488 !important;
}

/* ==========================================
   INPUT FIELDS
   ========================================== */

/* Numeric and text input containers */

[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="base-input"] {
    background-color: #F1F5F9 !important;
    border-radius: 8px !important;
}

/* Input elements */

[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background-color: #F1F5F9 !important;
    color: #102A43 !important;
}

/* Plus and minus buttons */

[data-testid="stNumberInput"] button {
    background-color: #F1F5F9 !important;
    color: #102A43 !important;
}

/* Dropdown fields */

[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
[data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stSelectbox"] [role="combobox"] {
    background-color: #F1F5F9 !important;
    color: #102A43 !important;
}

/* Dropdown container */

[data-testid="stSelectbox"] [data-baseweb="select"] {
    border-radius: 8px !important;
    overflow: hidden;
}

/* Input borders */

[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border: 1px solid #E2E8F0 !important;
}

/* Focused fields */

[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: #0D9488 !important;
    box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.12);
}

/* Hover effect for numeric buttons */

[data-testid="stNumberInput"] button:hover {
    background-color: #E2E8F0 !important;
    color: #0D9488 !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

encoder = (
    model.named_steps["prep"]
    .named_transformers_["nom"]
)

categories = {
    feature: values.tolist()
    for feature, values in zip(
        encoder.feature_names_in_,
        encoder.categories_
    )
}

previous_outcomes = [
    value for value in categories["poutcome"]
    if value != "no_previous"
]


# ==========================================
# 4. SESSION STATE AND DEMO PROFILES
# ==========================================

def clear_prediction():
    st.session_state["prediction"] = None
    st.session_state["processed_data"] = None


def load_profile(profile_name):
    profile = DEMO_PROFILES[profile_name]

    for key, value in profile.items():
        st.session_state[key] = value

    st.session_state["was_contacted"] = (
        profile["pdays"] != -1
    )

    if profile["pdays"] == -1:
        st.session_state["pdays"] = 30
        st.session_state["previous"] = 1

        st.session_state["poutcome"] = (
            previous_outcomes[0]
        )

    clear_prediction()


def reset_form():
    load_profile("Customer A")


def change_contact_history():
    if st.session_state["was_contacted"]:
        if st.session_state.get("pdays", -1) < 0:
            st.session_state["pdays"] = 30

        if st.session_state.get("previous", 0) < 1:
            st.session_state["previous"] = 1

        if st.session_state.get("poutcome") not in previous_outcomes:
            st.session_state["poutcome"] = previous_outcomes[0]

    clear_prediction()


if "initialized" not in st.session_state:
    load_profile("Customer A")
    st.session_state["initialized"] = True


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.title(":primary[:material/account_balance:] BankInsight")

    st.caption("Bank Marketing Analytics")

    st.divider()

    st.subheader("Quick Demo")

    st.write(
        "Load a predefined customer profile "
        "to explore the model."
    )

    st.button(
        "Customer A — New customer",
        on_click=load_profile,
        args=("Customer A",),
        width="stretch"
    )

    st.caption("No previous campaign history.")

    st.button(
        "Customer B — Returning customer",
        on_click=load_profile,
        args=("Customer B",),
        width="stretch"
    )

    st.caption("Successful previous campaign.")

    st.divider()

    st.button(
    "Reset form",
    icon=":material/restart_alt:",
    on_click=reset_form,
    width="stretch"
)

    st.divider()

    st.subheader("Model Status")

    st.success("Model ready")

    st.caption("Balanced Decision Tree")

    st.metric("F1-score", "0.4176")

    st.metric("Recall", "54.35%")

    st.divider()

    st.caption(
        "Introduction to Machine Learning\n\n"
        "Group 61 · 2026"
    )


# ==========================================
# 6. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-brand">BANKINSIGHT / ML ANALYTICS</div>
    <h1>Term Deposit Predictor</h1>
    <p>
        Predict whether a bank client is likely to
        subscribe to a term deposit using customer
        information and marketing campaign history.
    </p>
</div>
""", unsafe_allow_html=True)


prediction_tab, analytics_tab = st.tabs([
    "Make a Prediction",
    "Model Analytics"
])


# ==========================================
# 7. PREDICTION INTERFACE
# ==========================================

with prediction_tab:

    st.subheader("Customer Assessment")

    st.caption(
        "Enter customer information or select "
        "a demonstration profile from the sidebar."
    )

    left, right = st.columns(2)

    # CUSTOMER PROFILE

    with left:

        with st.container(border=True, key="card_customer"):

            st.subheader(
    ":primary[:material/person:] Customer Profile"
)
            st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                step=1,
                key="age",
                on_change=clear_prediction
            )

            st.selectbox(
                "Occupation",
                categories["job"],
                key="job",
                on_change=clear_prediction
            )

            st.selectbox(
                "Marital status",
                categories["marital"],
                key="marital",
                on_change=clear_prediction
            )

            st.selectbox(
                "Education",
                categories["education"],
                key="education",
                on_change=clear_prediction
            )

    # FINANCIAL PROFILE

    with right:

        with st.container(border=True, key="card_financial"):

            st.subheader(
        ":primary[:material/account_balance_wallet:] Financial Profile"
    )

            st.number_input(
                "Average yearly balance (€)",
                step=100,
                key="balance",
                on_change=clear_prediction
            )

            st.radio(
                "Credit in default",
                ["no", "yes"],
                horizontal=True,
                key="default",
                on_change=clear_prediction
            )

            st.radio(
                "Housing loan",
                ["no", "yes"],
                horizontal=True,
                key="housing",
                on_change=clear_prediction
            )

            st.radio(
                "Personal loan",
                ["no", "yes"],
                horizontal=True,
                key="loan",
                on_change=clear_prediction
            )

    left, right = st.columns(2)

    # CURRENT CAMPAIGN

    with left:

        with st.container(border=True, key="card_marketing"):

            st.subheader(
    ":primary[:material/call:] Marketing Campaign"
)

            st.selectbox(
                "Contact type",
                categories["contact"],
                key="contact",
                on_change=clear_prediction
            )

            col1, col2 = st.columns(2)

            with col1:

                st.number_input(
                    "Contact day",
                    min_value=1,
                    max_value=31,
                    step=1,
                    key="day",
                    on_change=clear_prediction
                )

            with col2:

                st.selectbox(
                    "Contact month",
                    categories["month"],
                    key="month",
                    on_change=clear_prediction
                )

            st.number_input(
                "Number of campaign contacts",
                min_value=1,
                step=1,
                key="campaign",
                on_change=clear_prediction
            )

    # PREVIOUS CAMPAIGN

    with right:

        with st.container(border=True, key="card_previous"):

            st.subheader(
    ":primary[:material/history:] Previous Campaign"
)

            st.checkbox(
                "Customer was contacted before",
                key="was_contacted",
                on_change=change_contact_history
            )

            if st.session_state["was_contacted"]:

                st.number_input(
                    "Days since previous contact",
                    min_value=0,
                    step=1,
                    key="pdays",
                    on_change=clear_prediction
                )

                st.number_input(
                    "Number of previous contacts",
                    min_value=1,
                    step=1,
                    key="previous",
                    on_change=clear_prediction
                )

                st.selectbox(
                    "Previous campaign outcome",
                    previous_outcomes,
                    key="poutcome",
                    on_change=clear_prediction
                )

            else:

                st.info(
                    "No previous campaign history. "
                    "Related features will be "
                    "assigned automatically."
                )

    # ==========================================
    # 8. PREDICTION
    # ==========================================

    if st.button(
    "Predict Subscription",
    icon=":material/analytics:",
    type="primary",
    width="stretch"
):

        clear_prediction()

        state = st.session_state

        customer = {
            "age": state["age"],
            "job": state["job"],
            "marital": state["marital"],
            "education": state["education"],
            "default": state["default"],
            "balance": state["balance"],
            "housing": state["housing"],
            "loan": state["loan"],
            "contact": state["contact"],
            "day": state["day"],
            "month": state["month"],
            "campaign": state["campaign"],
            "pdays": (
                state["pdays"]
                if state["was_contacted"]
                else -1
            ),
            "previous": (
                state["previous"]
                if state["was_contacted"]
                else 0
            ),
            "poutcome": (
                state["poutcome"]
                if state["was_contacted"]
                else "unknown"
            )
        }

        try:

            processed_data = preprocess_input(customer)

            if list(processed_data.columns) != list(
                model.feature_names_in_
            ):
                raise ValueError(
                    "Input features do not match the model."
                )

            prediction = int(
                model.predict(processed_data)[0]
            )

            state["prediction"] = prediction
            state["processed_data"] = processed_data

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    # ==========================================
    # 9. RESULT CARD
    # ==========================================

    if st.session_state["prediction"] is not None:

        prediction = st.session_state["prediction"]

        if prediction == 1:

            st.markdown("""
            <div class="result-card">
                <div class="result-label">
                    PREDICTION RESULT · CLASS 1
                </div>
                <div class="result-yes">
                    ✓ Likely to subscribe
                </div>
                <div class="result-description">
                    The model predicts that this client
                    will subscribe to a term deposit.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div class="result-label">
                    PREDICTION RESULT · CLASS 0
                </div>
                <div class="result-no">
                    Unlikely to subscribe
                </div>
                <div class="result-description">
                    The model predicts that this client
                    will not subscribe to a term deposit.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "This prediction is an estimate, "
            "not a guarantee of customer behavior."
        )

        with st.expander("View processed input data"):

            processed_display = (
                st.session_state["processed_data"]
                .T
                .rename(columns={0: "Value"})
            )

            processed_display["Value"] = (
                processed_display["Value"].astype(str)
            )

            st.dataframe(
                processed_display,
                width="stretch"
            )


# ==========================================
# 10. MODEL ANALYTICS
# ==========================================

with analytics_tab:

    st.subheader(":primary[:material/monitoring:] Model Performance")

    st.caption(
        "Evaluation results on the held-out test set."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "82.26%")
    col2.metric("Precision", "33.90%")
    col3.metric("Recall", "54.35%")
    col4.metric("F1-score", "0.4176")

    st.write("")

    left, right = st.columns(2)

    # CONFUSION MATRIX

    with left:

        with st.container(border=True):

            st.subheader(":primary[:material/grid_view:] Confusion Matrix")

            matrix_data = pd.DataFrame({
                "Actual": [
                    "No", "No", "Yes", "Yes"
                ],
                "Predicted": [
                    "No", "Yes", "No", "Yes"
                ],
                "Count": [
                    6864, 1121, 483, 575
                ],
                "Type": [
                    "TN", "FP", "FN", "TP"
                ]
            })

            base = alt.Chart(matrix_data).encode(

                x=alt.X(
                    "Predicted:N",
                    sort=["No", "Yes"],
                    title="Predicted label"
                ),

                y=alt.Y(
                    "Actual:N",
                    sort=["No", "Yes"],
                    title="Actual label"
                )
            )

            heatmap = base.mark_rect(
                cornerRadius=8
            ).encode(

                color=alt.Color(
                    "Count:Q",
                    scale=alt.Scale(
                        range=["#E0F2F1", "#115E59"]
                    ),
                    legend=None
                ),

                tooltip=[
                    "Actual",
                    "Predicted",
                    "Type",
                    "Count"
                ]
            )

            labels = base.mark_text(
                fontSize=24,
                fontWeight="bold"
            ).encode(

                text=alt.Text(
                    "Count:Q",
                    format=","
                ),

                color=alt.condition(
                    alt.datum.Count > 3000,
                    alt.value("#FFFFFF"),
                    alt.value("#102A43")
                )
            )

            st.altair_chart(
                (heatmap + labels).properties(
                    height=280
                ),
                width="stretch"
            )

    # CLASS DISTRIBUTION

    with right:

        with st.container(border=True):

            st.subheader(":primary[:material/donut_large: ]Class Distribution")

            distribution = pd.DataFrame({
                "Subscription": ["No", "Yes"],
                "Count": [39922, 5289]
            })

            distribution["Percentage"] = (
                distribution["Count"]
                / distribution["Count"].sum()
            )

            donut = alt.Chart(distribution).mark_arc(
                innerRadius=65,
                outerRadius=110
            ).encode(

                theta=alt.Theta("Count:Q"),

                color=alt.Color(
                    "Subscription:N",
                    scale=alt.Scale(
                        domain=["No", "Yes"],
                        range=["#102A43", "#0D9488"]
                    ),
                    legend=alt.Legend(
                        orient="bottom"
                    )
                ),

                tooltip=[
                    "Subscription",
                    "Count",
                    alt.Tooltip(
                        "Percentage:Q",
                        format=".1%"
                    )
                ]
            ).properties(height=280)

            st.altair_chart(
                donut,
                width="stretch"
            )

            st.caption(
                "88.3% non-subscribers · "
                "11.7% subscribers"
            )

    # FEATURE IMPORTANCE

    with st.container(border=True):

        st.subheader(":primary[:material/bar_chart:] Feature Importance")

        st.caption(
            "Top 10 transformed features ranked "
            "by Decision Tree impurity-based importance."
        )

        feature_names = (
            model.named_steps["prep"]
            .get_feature_names_out()
        )

        importance_values = (
            model.named_steps["clf"]
            .feature_importances_
        )

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        importance["Feature"] = (
            importance["Feature"]
            .str.replace(
                r"^(num|nom|bin)__",
                "",
                regex=True
            )
        )

        importance = (
            importance
            .sort_values(
                "Importance",
                ascending=False
            )
            .head(10)
        )

        importance_chart = alt.Chart(
            importance
        ).mark_bar(
            color="#0D9488",
            cornerRadiusEnd=5
        ).encode(

            x=alt.X(
                "Importance:Q",
                title="Feature importance"
            ),

            y=alt.Y(
                "Feature:N",
                sort="-x",
                title=None
            ),

            tooltip=[
                "Feature",
                alt.Tooltip(
                    "Importance:Q",
                    format=".4f"
                )
            ]

        ).properties(height=350)

        st.altair_chart(
            importance_chart,
            width="stretch"
        )

        st.caption(
            "Feature importance describes the model's "
            "use of features, not causal relationships."
        )

    # DEPLOYMENT VALIDATION

    with st.container(border=True):

        st.subheader(":primary[:material/verified:] Deployment Validation")

        st.success(
            "All deployment consistency tests passed locally."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Test records", "9,043")
        col2.metric("Matching predictions", "9,043")
        col3.metric("Match rate", "100%")

        st.progress(1.0)

        st.caption(
            "Predictions generated by the local application "
            "were identical to the original Notebook "
            "predictions on the test set. This does not "
            "mean the model has 100% accuracy."
        )

    # MODEL INFORMATION

    with st.container(border=True):

        st.subheader(":primary[:material/info:] About the Model")

        st.markdown("""
        | Parameter | Value |
        |---|---|
        | Algorithm | Balanced Decision Tree |
        | Maximum depth | 6 |
        | Class weight | Balanced |
        | Dataset | UCI Bank Marketing |
        | Total records | 45,211 |
        | Training records | 36,168 |
        | Test records | 9,043 |
        | Raw input features | 15 |
        | Model input features | 16 |
        | Target | Term deposit subscription |
        """)

        st.write(
            "The Balanced Decision Tree was selected "
            "because it achieved the highest F1-score "
            "among the evaluated models."
        )

    with st.expander(":material/warning: Model Limitations"):

        st.markdown("""
        - The dataset is imbalanced.
        - The model may miss potential subscribers.
        - Predictions rely on historical campaign data.
        - Campaign contact counts must be known at
          prediction time.
        - Model performance may change on new data.
        - The application is intended for educational
          purposes, not real banking decisions.
        """)


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    BankInsight · Introduction to Machine Learning
    <br>
    Group 61 · 2026
</div>
""", unsafe_allow_html=True)
