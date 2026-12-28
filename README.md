# 📡 Telecom Customer Churn Prediction

### Turning Customer Data into Smarter Retention Strategies.

<p align="center">

![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge&logo=opensourceinitiative&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=flat-square&logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243?style=flat-square&logo=numpy)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)

![GitHub](https://img.shields.io/badge/GitHub-Version_Control-181717?style=flat-square&logo=github)
![Domain](https://img.shields.io/badge/Domain-Telecommunications-blue?style=flat-square)

</p>

An end-to-end Machine Learning project that explores customer behavior, uncovers churn patterns, and predicts customers who are likely to discontinue their telecom services.

---

## 🌟 Overview

What makes a customer leave a telecom company?

Is it pricing, service quality, contract type, or customer experience?

**Telecom Customer Churn Prediction** uses Data Analytics and Machine Learning to investigate these questions and identify customers who may be at risk of leaving.

The goal is not just to predict churn, but to transform customer data into meaningful business insights that can support better retention decisions.

## 🎯 Project Goals

- Understand customer behavior and churn patterns.
- Identify the major factors contributing to customer attrition.
- Clean, transform, and prepare raw customer data.
- Perform Exploratory Data Analysis (EDA).
- Develop predictive Machine Learning models.
- Evaluate model performance using appropriate metrics.
- Generate actionable insights for customer retention.

## 📊 Dataset Overview

**Dataset:** Telco Customer Churn

| Attribute | Details |
|---|---|
| Total Customers | 7,043 |
| Total Features | 21 |
| Prediction Target | Churn |
| Problem Type | Binary Classification |
| Domain | Telecommunications |

The dataset includes customer demographics, account information, subscribed services, contract details, billing information, and churn status.

## 🔍 Business Questions

1. What percentage of customers are leaving the company?
2. Which contract types experience the highest churn?
3. Does monthly billing influence customer retention?
4. Which telecom services are associated with higher churn?
5. Which customer segments are most likely to discontinue services?

## ⚙️ Project Workflow

1. Data Collection and Understanding
2. Data Inspection and Cleaning
3. Exploratory Data Analysis
4. Data Preprocessing
5. Feature Engineering and Encoding
6. Machine Learning Model Development
7. Model Evaluation and Comparison
8. Customer Churn Prediction
9. Business Insights and Interpretation

## 🤖 Machine Learning Models

The project explores classification algorithms such as:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

## 📈 Model Evaluation

Model performance is assessed using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

These metrics help evaluate prediction quality, particularly the model's ability to identify customers who are likely to churn.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/NehaVerma-coder/Telecom-customer-churn-prediction.git
```

### 2. Navigate to the Project

```bash
cd Telecom-customer-churn-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

For Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

- **API runtime only** (used by Docker & Vercel):

```bash
pip install -r requirements.txt
```

- **Streamlit dashboard**:

```bash
pip install -r requirements-dashboard.txt
```

- **Tests, notebooks, and full development environment**:

```bash
pip install -r requirements-dev.txt
```

### 6. Configure Environment Variables

Copy `.env.example` to `.env` (optional — defaults match the example placeholders):

```powershell
Copy-Item .env.example .env
```

Available variables:
- `MODEL_PATH` (default: `artifacts/churn_pipeline.joblib`)
- `MODEL_VERSION` (default: `1.0.0`)

### 7. Run Locally

- **FastAPI REST API** (`http://127.0.0.1:8000`, interactive docs at `/docs`):

```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

- **Streamlit Dashboard** (`http://127.0.0.1:8501`):

```bash
streamlit run app.py
```

- **Jupyter Notebook**:

```bash
jupyter notebook
```

### 8. Run Tests & Retrain Model

```bash
python -m pytest -v
```

To retrain the production pipeline (`artifacts/churn_pipeline.joblib` and `artifacts/metadata.json`):

```bash
python scripts/train_model.py
```

## 🐳 Docker Deployment (Local)

Ports bind to `127.0.0.1` so local services are not exposed publicly.

### FastAPI API (default)

```bash
# Build and start with Docker Compose
docker compose up -d --build

# Or build and run directly with Docker
docker build --target api -t telecom-churn-api:local .
docker run --rm -p 127.0.0.1:8000:8000 telecom-churn-api:local
```

Verify the running service:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"Yes\",\"Dependents\":\"No\",\"tenure\":1,\"PhoneService\":\"No\",\"MultipleLines\":\"No phone service\",\"InternetService\":\"DSL\",\"OnlineSecurity\":\"No\",\"OnlineBackup\":\"Yes\",\"DeviceProtection\":\"No\",\"TechSupport\":\"No\",\"StreamingTV\":\"No\",\"StreamingMovies\":\"No\",\"Contract\":\"Month-to-month\",\"PaperlessBilling\":\"Yes\",\"PaymentMethod\":\"Electronic check\",\"MonthlyCharges\":29.85,\"TotalCharges\":29.85}"
```

### Streamlit Dashboard (optional Compose profile)

```bash
docker compose --profile dashboard up -d --build
```

Stop services:

```bash
docker compose --profile dashboard down
```

## ▲ Vercel Deployment

Only the **FastAPI API (`api/app.py`)** is compatible with Vercel's Python serverless ASGI runtime (`vercel.json` routes all requests to `api/app.py` and `.vercelignore` excludes notebooks, datasets, tests, and the Streamlit app).

```bash
# Deploy with Vercel CLI (requires a Vercel account and login)
npx vercel
npx vercel --prod
```

Optional Vercel project environment variables: `MODEL_PATH` (`artifacts/churn_pipeline.joblib`) and `MODEL_VERSION` (`1.0.0`).

### Limitations & Alternatives

- **Bundle size:** Vercel's standard Python Function limit is 500 MB uncompressed (larger ML bundles require enabling Fluid Compute / Large Functions). Keep root `requirements.txt` limited to API runtime packages.
- **No root `/` route:** The FastAPI app serves `/health`, `/predict`, `/docs`, and `/openapi.json` (requests to `/` return 404).
- **Streamlit (`app.py`) is not supported on Vercel** because it requires a persistent WebSocket server. Host the dashboard on **Streamlit Community Cloud**, **Hugging Face Spaces**, **Render**, **Railway**, or **Fly.io** (the `dashboard` stage in `Dockerfile` can be used directly on container hosts).

## 💡 Expected Business Impact

This project aims to help telecom businesses:

- Identify customers at risk of leaving.
- Understand the reasons behind customer churn.
- Develop targeted customer retention strategies.
- Make data-driven business decisions.
- Improve customer satisfaction and long-term loyalty.

## 📌 Current Status

🚧 **Project In Progress**

More analysis, model development, and performance evaluation are being added.

## 👩‍💻 Author

**Neha Verma**

B.Tech | Information Technology  
Madhav Institute of Technology and Science, Gwalior

[GitHub Profile](https://github.com/NehaVerma-coder)

---

<div align="center">

### 📡 Turning Data into Decisions. Predicting Churn. Retaining Customers.

*Built with Python, Data Analytics & Machine Learning.*

</div>
