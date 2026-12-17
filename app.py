"""
Customer Churn Predictor - Streamlit frontend
Run with:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

# ----------------------------------------------------------------------
# 1. Load the model saved by train.ipynb
# ----------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
MODEL_PATHS = [
    HERE / "Train" / "models" / "best_churn_model.joblib",
    HERE / "models" / "best_churn_model.joblib",
    HERE.parent / "models" / "best_churn_model.joblib",
]


@st.cache_resource
def load_package():
    for path in MODEL_PATHS:
        if path.exists():
            return joblib.load(path), path
    # Fallback: search every subfolder for the model file
    found = list(HERE.rglob("best_churn_model.joblib"))
    if found:
        return joblib.load(found[0]), found[0]
    return None, None


package, model_path = load_package()
if package is None:
    st.error("Model file not found. Run train.ipynb first so that "
             "`models/best_churn_model.joblib` is created.")
    st.stop()

model = package["model"]
scaler = package["scaler"]
feature_names = package["feature_names"]
model_name = package.get("model_name", type(model).__name__)

# ----------------------------------------------------------------------
# 2. Same preprocessing as preprocess.ipynb
# ----------------------------------------------------------------------
TENURE_BINS = [0, 12, 24, 36, 48, 60, 72]
TENURE_LABELS = ["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
BINARY_MAP = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
BINARY_COLS = ["gender", "Partner", "Dependents", "PaperlessBilling"]

REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw customer rows into the exact columns the model was trained on."""
    df = raw.copy()
    df.columns = df.columns.str.strip()
    df = df.drop(columns=["customerID", "Churn"], errors="ignore")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS,
                                labels=TENURE_LABELS, include_lowest=True)
    df = df.drop(columns=["tenure"])

    for col in BINARY_COLS:
        df[col] = df[col].map(BINARY_MAP)

    # No drop_first here: with only one row it would drop the only category.
    # Reindexing to the training columns removes the extra ones and fills
    # the "dropped first" categories with 0, which gives the same result.
    df = pd.get_dummies(df, dtype=int)
    return df.reindex(columns=feature_names, fill_value=0)


def predict_proba(features: pd.DataFrame):
    data = scaler.transform(features) if scaler is not None else features
    return model.predict_proba(data)[:, 1]


def risk_label(prob: float, threshold: float) -> str:
    if prob >= max(threshold, 0.7):
        return "🔴 High risk"
    if prob >= threshold:
        return "🟠 Medium risk"
    return "🟢 Low risk"


# ----------------------------------------------------------------------
# 3. Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Churn threshold", 0.10, 0.90, 0.50, 0.05,
        help="A customer is flagged as 'will churn' if the probability is at "
             "or above this value. Lower it to catch more churners (higher "
             "recall) at the cost of more false alarms.",
    )
    st.divider()
    st.caption(f"**Model:** {model_name}")
    st.caption(f"**Features:** {len(feature_names)}")

st.title("📉 Customer Churn Predictor")
st.write("Enter a customer's details to estimate how likely they are to leave.")

tab_single, tab_batch = st.tabs(["👤 Single customer", "📂 Batch (CSV upload)"])

# ----------------------------------------------------------------------
# 4. Tab 1: single customer
# ----------------------------------------------------------------------
with tab_single:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        if phone == "No":
            st.selectbox("Multiple lines", ["No phone service"],
                         disabled=True, key="ml_off")
            multiple_lines = "No phone service"
        else:
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes"], key="ml_on")

        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        no_net = internet == "No"

        def service(label):
            if no_net:
                st.selectbox(label, ["No internet service"],
                             disabled=True, key=f"{label}_off")
                return "No internet service"
            return st.selectbox(label, ["No", "Yes"], key=f"{label}_on")

        online_security = service("Online security")
        online_backup = service("Online backup")
        device_protection = service("Device protection")
        tech_support = service("Tech support")
        streaming_tv = service("Streaming TV")
        streaming_movies = service("Streaming movies")

    with col3:
        st.subheader("Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ])
        monthly = st.number_input("Monthly charges ($)", 0.0, 500.0, 70.0, 0.5)
        auto_total = st.checkbox("Auto-calculate total charges (monthly × tenure)", True)
        if auto_total:
            total = round(monthly * tenure, 2)
            st.caption(f"Total charges: **${total:,.2f}**")
        else:
            total = st.number_input("Total charges ($)", 0.0, 100000.0, 0.0, 10.0)

    st.divider()

    if st.button("🔮 Predict churn", type="primary", use_container_width=True):
        raw = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }])

        features = build_features(raw)
        prob = float(predict_proba(features)[0])
        will_churn = prob >= threshold

        st.subheader("Result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Churn probability", f"{prob:.1%}")
        r2.metric("Prediction", "Will churn" if will_churn else "Will stay")
        r3.metric("Risk level", risk_label(prob, threshold))
        st.progress(min(max(prob, 0.0), 1.0))

        if will_churn:
            st.error("This customer is likely to leave.")
        else:
            st.success("This customer is likely to stay.")

        # Simple, rule-based retention ideas
        tips = []
        if contract == "Month-to-month":
            tips.append("Offer a discount for moving to a one- or two-year contract.")
        if internet == "Fiber optic" and tech_support == "No":
            tips.append("Offer free or discounted tech support for fiber customers.")
        if payment == "Electronic check":
            tips.append("Encourage automatic payment (card or bank transfer).")
        if tenure <= 12:
            tips.append("New customer: send a welcome or check-in offer in the first year.")
        if will_churn and tips:
            st.markdown("**💡 Retention ideas**")
            for tip in tips:
                st.markdown(f"- {tip}")

        # What influenced the prediction
        with st.expander("Why this prediction?"):
            if hasattr(model, "coef_") and scaler is not None:
                scaled = scaler.transform(features)[0]
                contrib = pd.Series(model.coef_[0] * scaled, index=feature_names)
                top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
                st.caption("Positive values push towards churn, negative values push towards staying.")
                st.bar_chart(top.sort_values())
            elif hasattr(model, "feature_importances_"):
                imp = pd.Series(model.feature_importances_, index=feature_names)
                st.caption("Most important features for this model overall.")
                st.bar_chart(imp.sort_values(ascending=False).head(8))
            else:
                st.write("No explanation available for this model type.")

# ----------------------------------------------------------------------
# 5. Tab 2: batch prediction
# ----------------------------------------------------------------------
with tab_batch:
    st.write("Upload a CSV in the same format as your raw data "
             "(`customerID` and `Churn` columns are optional).")
    uploaded = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded is not None:
        data = pd.read_csv(uploaded)
        data.columns = data.columns.str.strip()
        missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]

        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            probs = predict_proba(build_features(data))
            result = data.copy()
            result["Churn_Probability"] = probs.round(4)
            result["Prediction"] = ["Will churn" if p >= threshold else "Will stay" for p in probs]

            n_churn = int((probs >= threshold).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Customers", f"{len(result):,}")
            m2.metric("Predicted to churn", f"{n_churn:,}")
            m3.metric("Churn rate", f"{n_churn / len(result):.1%}")

            st.dataframe(result.sort_values("Churn_Probability", ascending=False),
                         use_container_width=True)
            st.download_button("⬇️ Download predictions", result.to_csv(index=False).encode("utf-8"),
                               "churn_predictions.csv", "text/csv")
