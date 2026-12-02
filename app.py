
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    get_feature_columns,
    load_inference_logs,
    log_inference,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).parent

MODEL_PATH = ROOT / "deployment" / "final_model.pkl"
SCHEMA_PATH = ROOT / "deployment" / "input_schema.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
COMPARISON_PATH = ROOT / "reports" / "reference" / "model_comparison.csv"

st.set_page_config(
    page_title="HotelGuard | Booking Intelligence",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# PREMIUM LIGHT UI
# ==========================================================

st.markdown("""
<style>

/* ---------- GLOBAL ---------- */

.stApp {
    background: #F4F7FC;
    color: #14243A;
}

[data-testid="stHeader"] {
    background: rgba(244, 247, 252, 0.95);
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1320px;
    padding-top: 3rem !important;
    padding-bottom: 3rem !important;
}

/* ---------- TYPOGRAPHY ---------- */

h1, h2, h3, h4 {
    color: #14243A !important;
    font-weight: 750 !important;
    letter-spacing: -0.5px;
}

h1 {
    font-size: 34px !important;
}

h2 {
    font-size: 24px !important;
}

h3 {
    font-size: 18px !important;
}

p, label, span {
    color: #40516A;
}

[data-testid="stWidgetLabel"] p {
    color: #24364F !important;
    font-weight: 600 !important;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E4EAF2;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

.brand-title {
    font-size: 25px;
    font-weight: 800;
    color: #14243A;
    letter-spacing: -0.8px;
    margin-bottom: 2px;
}

.brand-subtitle {
    color: #8290A5;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}

.sidebar-label {
    font-size: 11px;
    font-weight: 800;
    color: #8491A5;
    letter-spacing: 1.5px;
    margin-top: 24px;
    margin-bottom: 10px;
}

/* ---------- PAGE HEADER ---------- */

.page-header {
    padding: 12px 0 28px 0;
    margin-bottom: 10px;
}

.page-eyebrow {
    display: block;
    color: #2563EB !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin: 0 0 12px 2px;
    line-height: 1.6;
}

.page-title {
    color: #14243A !important;
    font-size: 36px !important;
    font-weight: 800 !important;
    letter-spacing: -1.1px;
    line-height: 1.25 !important;
    margin: 0 0 10px 0;
    padding: 0;
}

.page-subtitle {
    color: #52647A !important;
    font-size: 15px;
    line-height: 1.6;
    margin: 0;
}

/* ---------- INPUTS ---------- */

[data-baseweb="input"] > div,
[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #D6DFEA !important;
    border-radius: 9px !important;
}

[data-baseweb="input"] input {
    color: #14243A !important;
    background: transparent !important;
}

[data-baseweb="select"] div {
    color: #14243A !important;
}

[data-baseweb="select"] svg {
    fill: #52647B !important;
}

[data-testid="stNumberInput"] button {
    color: #2563EB !important;
    background: #F1F5FB !important;
    border: none !important;
}

/* ---------- BUTTONS ---------- */

.stButton button,
.stFormSubmitButton button {
    border-radius: 9px !important;
    font-weight: 700 !important;
    min-height: 43px;
}

.stButton button[kind="primary"],
.stFormSubmitButton button[kind="primary"] {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #2563EB !important;
}

.stButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover {
    background: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
}

/* ---------- METRIC CARDS ---------- */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E3EAF3;
    border-radius: 13px;
    padding: 19px 20px;
    box-shadow: 0 3px 12px rgba(25, 45, 75, 0.035);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #14243A !important;
    font-weight: 750 !important;
}

/* ---------- RESULT ---------- */

.result-box {
    background: #FFFFFF;
    border: 1px solid #DCE5F0;
    border-radius: 16px;
    padding: 25px;
    margin-top: 22px;
}

.result-title {
    color: #14243A;
    font-size: 22px;
    font-weight: 800;
}

.result-description {
    color: #64748B;
    font-size: 14px;
}

/* ---------- DATAFRAME ---------- */

[data-testid="stDataFrame"] {
    border: 1px solid #E3EAF3;
    border-radius: 12px;
    overflow: hidden;
}

/* ---------- ALERTS ---------- */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* ---------- DIVIDERS ---------- */

hr {
    border-color: #E5EAF2 !important;
}

/* ---------- FOOTER ---------- */

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD MODEL AND FILES
# ==========================================================

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data
def load_schema():
    if SCHEMA_PATH.exists():
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


model = load_model()
schema = load_schema()
metrics = load_metrics()


# ==========================================================
# HELPERS
# ==========================================================

def page_header(eyebrow, title, description):
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown(
        f'<div class="page-description">{description}</div>',
        unsafe_allow_html=True,
    )


def options_for(field):
    categorical = schema.get("categorical_options", {})

    if field in categorical:
        return categorical[field]

    if field == "agent":
        return schema.get("agent_options", [])

    if field == "arrival_date_year":
        return sorted(
            pd.read_csv("data/raw/hotel_bookings.csv")["arrival_date_year"]
            .dropna()
            .unique()
            .tolist()
    )

    return []


DEFAULTS = {
    "lead_time": 30,
    "arrival_date_week_number": 27,
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "booking_changes": 0,
    "days_in_waiting_list": 0,
    "adr": 100.0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 1,
}


def numeric_input(field, label=None):
    minimum, maximum = schema.get(
        "numeric_ranges", {}
    ).get(field, [0, 100])

    default = DEFAULTS.get(field, minimum)
    default = max(minimum, min(maximum, default))

    if field == "adr":
        return st.number_input(
            label or "Average Daily Rate",
            min_value=float(minimum),
            max_value=float(maximum),
            value=float(default),
            step=1.0,
            key=f"input_{field}",
        )

    return st.number_input(
        label or field.replace("_", " ").title(),
        min_value=int(minimum),
        max_value=int(maximum),
        value=int(default),
        step=1,
        key=f"input_{field}",
    )


def select_input(field):
    options = options_for(field)

    if not options:
        return None

    preferred = {
        "hotel": "City Hotel",
        "meal": "BB",
        "country": "PRT",
        "arrival_date_month": "July",
        "deposit_type": "No Deposit",
    }

    default = preferred.get(field)
    index = options.index(default) if default in options else 0

    if field == "agent" and 9 in options:
        index = options.index(9)

    return st.selectbox(
        field.replace("_", " ").title(),
        options,
        index=index,
        key=f"input_{field}",
    )


# ==========================================================
# BOOKING FORM
# ==========================================================

def booking_form():

    input_columns = schema.get("input_columns", [])

    if not input_columns:
        st.error("Input schema not found in deployment/input_schema.json")
        return None, False

    values = {}

    with st.form("booking_prediction_form"):

        # SECTION 1
        st.markdown("### 👤 Guest Information")
        st.caption("Enter the guest details and booking history.")

        guest_fields = [
            "adults",
            "children",
            "babies",
            "lead_time",
            "is_repeated_guest",
            "previous_cancellations",
            "previous_bookings_not_canceled",
        ]

        cols = st.columns(3)

        for i, field in enumerate(guest_fields):
            if field in input_columns:
                with cols[i % 3]:
                    values[field] = numeric_input(field)

        st.divider()

        # SECTION 2
        st.markdown("### 🛏️ Stay Information")
        st.caption("Select the hotel and expected arrival and stay dates.")

        stay_fields = [
            "hotel",
            "arrival_date_year",
            "arrival_date_month",
            "arrival_date_week_number",
            "arrival_date_day_of_month",
            "stays_in_weekend_nights",
            "stays_in_week_nights",
        ]

        cols = st.columns(3)

        for i, field in enumerate(stay_fields):
            if field not in input_columns:
                continue

            with cols[i % 3]:
                if options_for(field):
                    values[field] = select_input(field)
                else:
                    values[field] = numeric_input(field)

        st.divider()

        # SECTION 3
        st.markdown("### 🏨 Booking Preferences")
        st.caption("Provide room, meal and distribution information.")

        category_fields = [
            "meal",
            "country",
            "market_segment",
            "distribution_channel",
            "reserved_room_type",
            "deposit_type",
            "customer_type",
            "agent",
        ]

        cols = st.columns(2)

        for i, field in enumerate(category_fields):
            if field in input_columns:
                with cols[i % 2]:
                    values[field] = select_input(field)

        st.divider()

        # SECTION 4
        st.markdown("### ✨ Additional Booking Details")
        st.caption("Add pricing, parking and special request information.")

        extra_fields = [
            "booking_changes",
            "days_in_waiting_list",
            "adr",
            "required_car_parking_spaces",
            "total_of_special_requests",
        ]

        cols = st.columns(3)

        for i, field in enumerate(extra_fields):
            if field in input_columns:
                with cols[i % 3]:
                    values[field] = numeric_input(field)

        st.markdown("""
        <style>
        .st-key-predict_booking_submit button,
        .st-key-predict_booking_submit button p {
            color: white !important;
        }
        </style>
        """, unsafe_allow_html=True)

        st.markdown("")
        submitted = st.form_submit_button(
            "Predict Booking Cancellation",
            type="primary",
            use_container_width=True,
            key="predict_booking_submit",
        )

    # Exact input order expected by the saved model.
    if submitted:
        missing = [c for c in input_columns if c not in values]

        if missing:
            st.error(f"Missing input fields: {missing}")
            return None, False

        input_df = pd.DataFrame(
            [[values[c] for c in input_columns]],
            columns=input_columns,
        )
        return input_df, True

    return None, False


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        '<div class="brand-title">🏨 HotelGuard</div>'
        '<div class="brand-subtitle">BOOKING INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Live Prediction",
            "Dashboard",
            "Model Analytics",
            "Drift Monitoring",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-label">SYSTEM STATUS</div>',
        unsafe_allow_html=True,
    )

    if model is not None:
        st.success("Production model is ready")
    else:
        st.error("Production model unavailable")

    sidebar_logs = load_inference_logs(INFERENCE_LOG_PATH)

    st.metric("Total Predictions", len(sidebar_logs))

    st.divider()

    st.caption("Hotel Booking Cancellation MLOps")
    st.caption("DVC  ·  MLflow  ·  Streamlit")


# ==========================================================
# PAGE 1 - LIVE PREDICTION
# ==========================================================

if page == "Live Prediction":

    page_header(
        "HOTELGUARD / PREDICTION",
        "Hotel Booking Cancellation Prediction",
        "Enter reservation details to estimate the likelihood of booking cancellation.",
    )

    if model is None:
        st.error("Production model not found.")
        st.code("python -m dvc repro")
        st.stop()

    if not schema:
        st.error("Input schema is missing.")
        st.stop()

    input_data, submitted = booking_form()

    if submitted and input_data is not None:

        try:
            prediction = model.predict(input_data)[0]

            probabilities = None
            cancel_probability = None

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]
                classes = list(model.classes_)

                if 1 in classes:
                    cancel_probability = float(
                        probabilities[classes.index(1)]
                    )

            # Production inference logging.
            log_inference(
                input_data,
                prediction,
                probabilities.tolist() if probabilities is not None else None,
            )

            st.divider()
            st.markdown("## Prediction Result")

            if int(prediction) == 1:
                st.error("### ⚠️ Booking likely to be cancelled")
                st.write(
                    "The model predicts that this reservation "
                    "has a higher likelihood of cancellation."
                )
            else:
                st.success("### ✓ Booking likely to be confirmed")
                st.write(
                    "The model predicts that this reservation "
                    "is likely to remain confirmed."
                )

            if cancel_probability is not None:

                c1, c2 = st.columns(2)

                with c1:
                    st.metric(
                        "Cancellation Probability",
                        f"{cancel_probability * 100:.2f}%",
                    )

                with c2:
                    st.metric(
                        "Confirmation Probability",
                        f"{(1 - cancel_probability) * 100:.2f}%",
                    )

                st.progress(cancel_probability)

            st.caption(
                "Predictions are estimates generated by the trained "
                "machine-learning model and are not guarantees."
            )

            st.info("Prediction successfully added to the inference log.")

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ==========================================================
# PAGE 2 - DASHBOARD
# ==========================================================

elif page == "Dashboard":

    page_header(
        "HOTELGUARD / OVERVIEW",
        "Booking Intelligence Dashboard",
        "An overview of production predictions and system activity.",
    )

    logs = load_inference_logs(INFERENCE_LOG_PATH)

    total = len(logs)

    if total and "predicted_class" in logs.columns:
        cancelled = (
            pd.to_numeric(logs["predicted_class"], errors="coerce") == 1
        ).sum()
    else:
        cancelled = 0

    rate = cancelled / total * 100 if total else 0

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Predictions", total)
    c2.metric("Predicted Cancellations", int(cancelled))
    c3.metric("Cancellation Prediction Rate", f"{rate:.1f}%")

    st.markdown("## System Overview")

    left, right = st.columns(2)

    with left:
        st.markdown("### Production Model")

        if model is not None:
            st.success("Final model is loaded and ready.")
        else:
            st.error("Model unavailable.")

        st.code("deployment/final_model.pkl")

    with right:
        st.markdown("### Reference Data")

        if REFERENCE_DATA_PATH.exists():
            st.success("Reference training data available.")
        else:
            st.warning("Reference data unavailable.")

        st.code(str(INFERENCE_LOG_PATH))

    st.divider()

    st.markdown("## Recent Predictions")

    if not logs.empty:
        st.dataframe(
            logs.tail(10),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No predictions yet. Start with Live Prediction.")


# ==========================================================
# PAGE 3 - MODEL ANALYTICS
# ==========================================================

elif page == "Model Analytics":

    page_header(
        "HOTELGUARD / MODEL PERFORMANCE",
        "Model Analytics",
        "Review final model evaluation and candidate model comparisons.",
    )

    if metrics:

        st.markdown("## Evaluation Metrics")

        numeric_metrics = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }

        if numeric_metrics:
            cols = st.columns(min(4, len(numeric_metrics)))

            for i, (key, value) in enumerate(numeric_metrics.items()):
                with cols[i % len(cols)]:
                    st.metric(
                        key.replace("_", " ").title(),
                        f"{value:.4f}",
                    )
        else:
            st.json(metrics)

    else:
        st.info("Metrics are unavailable. Run the DVC pipeline.")

    st.divider()

    st.markdown("## Candidate Model Comparison")

    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Model comparison report not found.")


# ==========================================================
# PAGE 4 - DRIFT MONITORING
# ==========================================================

elif page == "Drift Monitoring":

    page_header(
        "HOTELGUARD / PRODUCTION HEALTH",
        "Data Drift Monitoring",
        "Monitor changes in production booking data compared with training data.",
    )

    logs = load_inference_logs(INFERENCE_LOG_PATH)

    st.metric("Production Inferences Logged", len(logs))

    if logs.empty:

        st.info(
            "No inference records available. Make predictions "
            "from the Live Prediction page first."
        )

    else:

        st.markdown("""
        <style>
        .st-key-run_drift_analysis button,
        .st-key-run_drift_analysis button p {
            color: white !important;
        }
        </style>
        """, unsafe_allow_html=True)

        run_check = st.button(
            "Run Drift Analysis",
            type="primary",
            key="run_drift_analysis",
        )

        if run_check:

            if not REFERENCE_DATA_PATH.exists():
                st.error("Reference training data not found.")

            else:

                try:
                    reference_df = pd.read_csv(REFERENCE_DATA_PATH)

                    feature_columns = get_feature_columns(reference_df)

                    report = analyze_drift(
                        reference_df,
                        logs,
                        feature_columns=feature_columns,
                    )

                    st.divider()
                    st.markdown("## Drift Analysis Results")

                    if report["dataset_drift_detected"]:
                        st.error("Data drift detected")
                    else:
                        st.success("No significant dataset drift detected")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Drifted Features",
                        report["drifted_features"],
                    )

                    c2.metric(
                        "Total Features",
                        report["total_features"],
                    )

                    c3.metric(
                        "Drift Share",
                        f"{report['drift_share_pct']:.2f}%",
                    )

                    rows = []

                    for feature, details in report["features"].items():

                        rows.append({
                            "Feature": feature,
                            "Status": (
                                "DRIFT"
                                if details["drift_detected"]
                                else "HEALTHY"
                            ),
                            "P-value": round(details["p_value"], 5),
                            "KS Statistic": round(
                                details["ks_statistic"], 5
                            ),
                            "Reference Mean": round(
                                details["reference_mean"], 3
                            ),
                            "Production Mean": round(
                                details["current_mean"], 3
                            ),
                            "Mean Shift": round(
                                details["mean_shift"], 3
                            ),
                        })

                    st.markdown("### Feature-level Analysis")

                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True,
                    )

                except Exception as e:
                    st.error(f"Drift analysis error: {e}")

        st.divider()

        with st.expander("View Recent Inference Logs"):
            st.dataframe(
                logs.tail(20),
                use_container_width=True,
                hide_index=True,
            )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown(
    """
    <div class="footer">
        HOTELGUARD · BOOKING INTELLIGENCE PLATFORM<br>
        Hotel Booking Cancellation Prediction · MLOps
    </div>
    """,
    unsafe_allow_html=True,
)
