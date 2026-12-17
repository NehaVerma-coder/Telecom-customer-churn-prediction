from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom light styling for clean metric cards and headers
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .disclaimer-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffeeba;
        padding: 12px 16px;
        border-radius: 4px;
        margin-top: 15px;
        font-size: 0.9rem;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Constants & Paths
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "preprocess" / "data" / "processed_data_with_churn.csv"
MODEL_PKL_PATH = PROJECT_ROOT / "models" / "churn_model.pkl"
MODEL_JOBLIB_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
TRAIN_MODEL_PATH = PROJECT_ROOT / "train" / "models" / "best_churn_model.joblib"
PRODUCTION_MODEL_PATH = PROJECT_ROOT / "artifacts" / "churn_pipeline.joblib"

# The exact 34 feature columns used during training
FEATURE_COLUMNS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PaperlessBilling',
    'MonthlyCharges', 'TotalCharges', 'PhoneService_Yes',
    'MultipleLines_No phone service', 'MultipleLines_Yes',
    'InternetService_Fiber optic', 'InternetService_No',
    'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
    'OnlineBackup_No internet service', 'OnlineBackup_Yes',
    'DeviceProtection_No internet service', 'DeviceProtection_Yes',
    'TechSupport_No internet service', 'TechSupport_Yes',
    'StreamingTV_No internet service', 'StreamingTV_Yes',
    'StreamingMovies_No internet service', 'StreamingMovies_Yes',
    'Contract_One year', 'Contract_Two year',
    'PaymentMethod_Credit card (automatic)',
    'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check',
    'tenure_group_13-24', 'tenure_group_25-36', 'tenure_group_37-48',
    'tenure_group_49-60', 'tenure_group_61-72'
]

# ==============================================================================
# Helper Functions: Data & Model Loading
# ==============================================================================
@st.cache_data
def load_processed_data():
    """Load the preprocessed dataset used for KPIs and visualization."""
    if not DATA_PATH.is_file():
        return None
    try:
        df = pd.read_csv(DATA_PATH)
        return df
    except Exception as e:
        st.error(f"Error loading processed dataset: {e}")
        return None

@st.cache_resource
def load_model_package():
    """
    Load the trained model package.
    Supports the production pipeline and the legacy model locations.
    """
    candidates = (
        PRODUCTION_MODEL_PATH,
        TRAIN_MODEL_PATH,
        MODEL_PKL_PATH,
        MODEL_JOBLIB_PATH,
    )
    chosen_path = next((path for path in candidates if path.is_file()), None)

    if not chosen_path:
        searched = ", ".join(str(path) for path in candidates)
        return None, None, None, f"Model file not found. Searched: {searched}"

    try:
        loaded = joblib.load(chosen_path)
        if isinstance(loaded, dict):
            model = loaded.get("model")
            scaler = loaded.get("scaler")
            feature_names = loaded.get("feature_names", FEATURE_COLUMNS)
            return model, scaler, feature_names, None
        if hasattr(loaded, "feature_names_in_"):
            return loaded, None, list(loaded.feature_names_in_), None
        if hasattr(loaded, "named_steps"):
            return loaded, None, FEATURE_COLUMNS, None
        else:
            # Standalone estimator
            return loaded, None, FEATURE_COLUMNS, None
    except Exception as e:
        return None, None, None, f"Error reading model file: {e}"

def build_single_customer_features(
    gender, senior_citizen, partner, dependents, tenure, phone_service,
    multiple_lines, internet_service, online_security, online_backup,
    device_protection, tech_support, streaming_tv, streaming_movies,
    contract, paperless_billing, payment_method, monthly_charges, total_charges,
    feature_names
):
    """
    Translates raw customer form inputs into the exact 34 one-hot encoded
    and mapped features expected by the trained model.
    """
    # Start with all features initialized to 0
    row = {col: 0 for col in feature_names}

    # Binary mappings (consistent with preprocess.py: Male=1, Female=0, Yes=1, No=0)
    row['gender'] = 1 if gender == "Male" else 0
    row['SeniorCitizen'] = 1 if senior_citizen in ["Yes", 1] else 0
    row['Partner'] = 1 if partner == "Yes" else 0
    row['Dependents'] = 1 if dependents == "Yes" else 0
    row['PaperlessBilling'] = 1 if paperless_billing == "Yes" else 0

    # Numerical features
    row['MonthlyCharges'] = float(monthly_charges)
    row['TotalCharges'] = float(total_charges)

    # Categorical dummy mappings (drop_first=True rules)
    # PhoneService (reference: No)
    if phone_service == "Yes":
        row['PhoneService_Yes'] = 1

    # MultipleLines (reference: No)
    if multiple_lines == "No phone service":
        row['MultipleLines_No phone service'] = 1
    elif multiple_lines == "Yes":
        row['MultipleLines_Yes'] = 1

    # InternetService (reference: DSL)
    if internet_service == "Fiber optic":
        row['InternetService_Fiber optic'] = 1
    elif internet_service == "No":
        row['InternetService_No'] = 1

    # Optional Internet Add-on Services (reference: No)
    service_inputs = {
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies
    }
    for svc_name, svc_val in service_inputs.items():
        if svc_val == "No internet service":
            row[f"{svc_name}_No internet service"] = 1
        elif svc_val == "Yes":
            row[f"{svc_name}_Yes"] = 1

    # Contract (reference: Month-to-month)
    if contract == "One year":
        row['Contract_One year'] = 1
    elif contract == "Two year":
        row['Contract_Two year'] = 1

    # PaymentMethod (reference: Bank transfer (automatic))
    if payment_method == "Credit card (automatic)":
        row['PaymentMethod_Credit card (automatic)'] = 1
    elif payment_method == "Electronic check":
        row['PaymentMethod_Electronic check'] = 1
    elif payment_method == "Mailed check":
        row['PaymentMethod_Mailed check'] = 1

    # Tenure Group bins: 1-12 (reference), 13-24, 25-36, 37-48, 49-60, 61-72
    if 13 <= tenure <= 24:
        row['tenure_group_13-24'] = 1
    elif 25 <= tenure <= 36:
        row['tenure_group_25-36'] = 1
    elif 37 <= tenure <= 48:
        row['tenure_group_37-48'] = 1
    elif 49 <= tenure <= 60:
        row['tenure_group_49-60'] = 1
    elif tenure >= 61:
        row['tenure_group_61-72'] = 1

    return pd.DataFrame([row], columns=feature_names)

def build_raw_customer_features(
    gender, senior_citizen, partner, dependents, tenure, phone_service,
    multiple_lines, internet_service, online_security, online_backup,
    device_protection, tech_support, streaming_tv, streaming_movies,
    contract, paperless_billing, payment_method, monthly_charges, total_charges
):
    """Build raw inputs for the production scikit-learn pipeline."""
    return pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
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
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }])

# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/user-group-man-woman.png", width=70)
    st.title("Telco Churn Dashboard")
    st.markdown("""
    **Customer Churn** happens when a subscriber cancels their contract or leaves the service provider.
    
    This dashboard provides:
    - 📈 **Executive KPIs** & baseline metrics
    - 📊 **Visual insights** into customer trends
    - 🔮 **Single Customer Prediction** tool
    - 📂 **Custom CSV Upload** for quick dataset inspection
    """)
    st.markdown("---")
    st.caption("Built with Python, Scikit-Learn & Streamlit")

# ==============================================================================
# Header & Data Validation
# ==============================================================================
st.title("📊 Customer Churn Predictor Dashboard")
st.markdown(
    "Explore historical customer retention patterns and evaluate churn risk "
    "for individual customer profiles using machine learning."
)

df = load_processed_data()
model, scaler, feature_names, model_err = load_model_package()

if df is None:
    st.warning(
        f"⚠️ Processed dataset not found at `{DATA_PATH}`. "
        "Generate `preprocess/data/processed_data_with_churn.csv` before restarting the app."
    )

if model_err:
    st.error(f"⚠️ {model_err} Run `python scripts/train_model.py` from the project root.")

# ==============================================================================
# Section 1: Overview KPI Cards
# ==============================================================================
st.subheader("1. Executive Overview & KPIs")
st.markdown(
    "Key performance indicators calculated from the processed dataset. "
    "These metrics represent the baseline status of the customer base."
)

if df is not None:
    total_customers = len(df)
    churn_rate = (df['Churn'].mean()) * 100
    avg_monthly_charges = df['MonthlyCharges'].mean()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Customers", value=f"{total_customers:,}")
    with col2:
        st.metric(label="Overall Churn Rate", value=f"{churn_rate:.2f}%")
    with col3:
        st.metric(label="Average Monthly Charges", value=f"${avg_monthly_charges:.2f}")

    with st.expander("ℹ️ What do these numbers mean?"):
        st.write("""
        - **Total Customers**: The number of unique customer records evaluated.
        - **Overall Churn Rate**: The percentage of customers who discontinued their telecom service. A 26.5% rate means roughly 1 in every 4 customers left.
        - **Average Monthly Charges**: The average monthly bill paid by customers across all service tiers.
        """)
else:
    st.info("KPI metrics will appear once `data/processed_data_with_churn.csv` is loaded.")

st.markdown("---")

# ==============================================================================
# Section 2: Visual Insights
# ==============================================================================
st.subheader("2. Retention & Contract Analysis")
st.markdown("Visualizing churn proportions and how contract length relates to customer decisions.")

if df is not None:
    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Churn Distribution
    with chart_col1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        churn_counts = df['Churn'].value_counts()
        labels = ['Retained (No)', 'Churned (Yes)']
        colors = ['#2b7bba', '#e74c3c']

        bars = ax1.bar(labels, churn_counts.values, color=colors, width=0.55)
        ax1.set_ylabel("Number of Customers", fontsize=10)
        ax1.set_title("Customer Churn Distribution", fontsize=12, fontweight='bold')
        ax1.grid(axis='y', linestyle='--', alpha=0.5)

        for bar in bars:
            height = bar.get_height()
            percentage = (height / total_customers) * 100
            ax1.annotate(
                f'{height:,}\n({percentage:.1f}%)',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=9
            )
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    # Chart 2: Contract Type Breakdown (Reconstructed from One-Hot Encoded Columns)
    with chart_col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        
        # Contract mapping:
        # If Contract_Two year == 1 -> Two year
        # Elif Contract_One year == 1 -> One year
        # Else -> Month-to-month
        def get_contract(r):
            if r.get('Contract_Two year') == 1:
                return 'Two year'
            elif r.get('Contract_One year') == 1:
                return 'One year'
            return 'Month-to-month'

        contract_series = df.apply(get_contract, axis=1)
        contract_churn_df = pd.crosstab(contract_series, df['Churn'])
        contract_churn_df.columns = ['Retained', 'Churned']
        
        # Ensure ordered presentation
        order = ['Month-to-month', 'One year', 'Two year']
        contract_churn_df = contract_churn_df.reindex(order)

        contract_churn_df.plot(
            kind='bar',
            stacked=True,
            color=['#2b7bba', '#e74c3c'],
            ax=ax2,
            width=0.55
        )
        ax2.set_ylabel("Number of Customers", fontsize=10)
        ax2.set_xlabel("Contract Type", fontsize=10)
        ax2.set_title("Churn by Contract Type", fontsize=12, fontweight='bold')
        ax2.grid(axis='y', linestyle='--', alpha=0.5)
        ax2.legend(["Retained", "Churned"], loc="upper right")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.caption(
        "💡 **Key Insight:** Customers with **Month-to-Month** contracts represent the vast majority "
        "of churners. Long-term 1-year and 2-year commitments demonstrate significantly higher customer retention."
    )
else:
    st.info("Charts will display once the dataset is loaded.")

st.markdown("---")

# ==============================================================================
# Section 3: Single Customer Churn Prediction Form
# ==============================================================================
st.subheader("3. Single Customer Churn Predictor")
st.markdown(
    "Enter a customer's demographic, billing, and subscription details to estimate "
    "their likelihood of churn."
)

if model is None:
    st.warning("⚠️ Model is not currently available. Please train your model to activate predictions.")
else:
    with st.form("customer_prediction_form"):
        st.markdown("#### A. Customer Profile & Demographics")
        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen?", ["No", "Yes"])
        with fcol2:
            partner = st.selectbox("Has Partner?", ["No", "Yes"])
            dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
        with fcol3:
            tenure = st.slider(
                "Tenure (months with company)",
                min_value=1,
                max_value=72,
                value=12,
                help="How many months the customer has stayed with the service."
            )

        st.markdown("#### B. Subscribed Services")
        scol1, scol2, scol3 = st.columns(3)
        with scol1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        with scol2:
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        with scol3:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        st.markdown("#### C. Billing & Contract Details")
        bcol1, bcol2, bcol3 = st.columns(3)
        with bcol1:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        with bcol2:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
        with bcol3:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=18.0,
                max_value=150.0,
                value=65.0,
                step=1.0
            )
            # Default TotalCharges based on tenure * monthly charges
            suggested_total = round(float(tenure * monthly_charges), 2)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=18.0,
                max_value=10000.0,
                value=float(suggested_total),
                step=10.0
            )

        submit_btn = st.form_submit_button("🔮 Predict Customer Churn", use_container_width=True)

    if submit_btn:
        active_features = feature_names if feature_names else FEATURE_COLUMNS
        if "tenure" in active_features and "PhoneService" in active_features:
            input_df = build_raw_customer_features(
                gender=gender,
                senior_citizen=senior_citizen,
                partner=partner,
                dependents=dependents,
                tenure=tenure,
                phone_service=phone_service,
                multiple_lines=multiple_lines,
                internet_service=internet_service,
                online_security=online_security,
                online_backup=online_backup,
                device_protection=device_protection,
                tech_support=tech_support,
                streaming_tv=streaming_tv,
                streaming_movies=streaming_movies,
                contract=contract,
                paperless_billing=paperless_billing,
                payment_method=payment_method,
                monthly_charges=monthly_charges,
                total_charges=total_charges
            )
        else:
            input_df = build_single_customer_features(
                gender=gender,
                senior_citizen=senior_citizen,
                partner=partner,
                dependents=dependents,
                tenure=tenure,
                phone_service=phone_service,
                multiple_lines=multiple_lines,
                internet_service=internet_service,
                online_security=online_security,
                online_backup=online_backup,
                device_protection=device_protection,
                tech_support=tech_support,
                streaming_tv=streaming_tv,
                streaming_movies=streaming_movies,
                contract=contract,
                paperless_billing=paperless_billing,
                payment_method=payment_method,
                monthly_charges=monthly_charges,
                total_charges=total_charges,
                feature_names=active_features
            )

        # Scale features if scaler exists
        if scaler is not None:
            features_for_model = scaler.transform(input_df)
        else:
            features_for_model = input_df

        prediction = model.predict(features_for_model)[0]
        has_proba = hasattr(model, "predict_proba")
        churn_prob = model.predict_proba(features_for_model)[0][1] if has_proba else (1.0 if prediction == 1 else 0.0)

        st.markdown("### Prediction Outcome")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if prediction == 1 or churn_prob >= 0.50:
                st.error("🚨 **High Risk of Churn**")
            else:
                st.success("✅ **Low Risk (Likely to Retain)**")

            st.write(f"Estimated Churn Probability: **{churn_prob * 100:.1f}%**")
            st.progress(float(churn_prob))

        with res_col2:
            st.markdown("**Contextual Assessment:**")
            if churn_prob >= 0.50:
                st.write(
                    "This customer profile exhibits patterns commonly tied to churn, "
                    "such as short tenure, month-to-month billing, or payment via electronic check. "
                    "Consider offering a retention incentive or transitioning them to an annual contract."
                )
            else:
                st.write(
                    "This customer profile indicates solid loyalty characteristics, "
                    "such as longer tenure, bundled services, or automated payment methods."
                )

        # Disclaimer
        st.markdown("""
        <div class="disclaimer-box">
            ⚠️ <strong>Statistical Disclaimer:</strong> Predictions generated by this model are statistical 
            estimates based on historical patterns in the IBM/Telco dataset. They do not constitute real-world guarantees 
            or certainty of individual human behavior.
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ==============================================================================
# Section 4: Optional CSV Dataset Upload & Quick Analysis
# ==============================================================================
st.subheader("4. Custom Dataset Upload & Inspection")
st.markdown(
    "Optionally upload any customer CSV file to inspect its structure, view basic summary "
    "statistics, and verify column compatibility."
)

uploaded_file = st.file_uploader(
    "Choose a CSV file to inspect",
    type=["csv"],
    help="Upload a CSV formatted file for instant exploration."
)

if uploaded_file is not None:
    try:
        user_df = pd.read_csv(uploaded_file)
        st.success(f"File uploaded successfully! Loaded **{user_df.shape[0]} rows** and **{user_df.shape[1]} columns**.")

        # Data preview tabs
        tab1, tab2, tab3 = st.tabs(["📄 Data Preview", "📊 Summary Statistics", "🔍 Column Inspection"])

        with tab1:
            st.dataframe(user_df.head(10), use_container_width=True)

        with tab2:
            st.dataframe(user_df.describe(), use_container_width=True)

        with tab3:
            missing_vals = user_df.isnull().sum()
            col_info = pd.DataFrame({
                "Data Type": user_df.dtypes.astype(str),
                "Missing Values": missing_vals,
                "Missing (%)": (missing_vals / len(user_df) * 100).round(2)
            })
            st.dataframe(col_info, use_container_width=True)

        # Check if file has churn or matches training features
        if 'Churn' in user_df.columns:
            st.info(f"Target column 'Churn' detected in upload. Uploaded churn rate: {(user_df['Churn'].value_counts(normalize=True).get(1, 0) * 100):.1f}%")

    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty. Please provide a valid CSV containing data.")
    except pd.errors.ParserError:
        st.error("Could not parse the uploaded file. Please verify that it is a properly formatted CSV.")
    except Exception as e:
        st.error(f"Unexpected error while reading CSV: {e}")
