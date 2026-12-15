# Telecom-customer-churn-prediction
Machine Learning project to predict telecom customer churn
# 📊 Telecom Customer Churn Prediction

### Machine Learning | Data Analysis | Customer Retention

## 📌 Project Overview

Telecom Customer Churn Prediction is a Machine Learning project that aims to identify customers who are likely to leave a telecommunications company.

The project analyses customer information, service subscriptions, contract types, tenure and billing details to predict customer churn.

The main goal is to help telecom companies identify potential churners and take proactive steps to improve customer retention.

## 🎯 Problem Statement

Customer churn occurs when customers discontinue their services.

Acquiring new customers is often more expensive than retaining existing ones. Therefore, telecom companies need an effective way to identify customers who may leave.

This project develops a Machine Learning model that predicts customer churn and helps the retention team prioritise customers for retention offers.

## 📂 Dataset Information

**Dataset:** Telcom Customer Churn

- Total Records: 7,043 customers
- Total Columns: 21
- Target Variable: `Churn`
- File Format: CSV

**Dataset Source:**

[Kaggle – Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Important Features

| Feature | Description |
|---|---|
| customerID | Unique customer identifier |
| tenure | Number of months with the company |
| Contract | Customer contract type |
| PaymentMethod | Customer payment method |
| MonthlyCharges | Monthly bill amount |
| TotalCharges | Total amount charged |
| InternetService | Type of internet service |
| Churn | Whether the customer left |

## 🎯 Project Objectives

1. Download and understand the telecom customer dataset.
2. Clean and preprocess the raw data.
3. Perform Exploratory Data Analysis (EDA).
4. Answer five important business questions using visualisations.
5. Train and compare multiple Machine Learning models.
6. Evaluate model performance using appropriate metrics.
7. Select a suitable decision threshold.
8. Save the complete trained model pipeline.
9. Develop a prediction API using FastAPI.
10. Build a frontend to display customer churn predictions.

## 📈 Five Business Questions

The project focuses on answering these questions:

**1. What percentage of customers churn?**

- Analyse the overall customer churn rate.
- Visualisation: Count Plot.

**2. How does churn differ by contract type?**

- Compare churn across month-to-month, one-year and two-year contracts.
- Visualisation: Grouped Bar Chart.

**3. How does customer tenure relate to churn?**

- Understand whether customers leave early or after staying for a longer period.
- Visualisation: Histogram Split by Churn.

**4. Do monthly charges and internet services affect churn?**

- Compare monthly charges and internet service categories.
- Visualisation: Box Plot.

**5. How accurately can we identify potential churners?**

- Evaluate prediction performance and select an appropriate decision threshold.
- Methods: Confusion Matrix, Precision, Recall and ROC Curve.

## 🧹 Data Preprocessing

The raw dataset requires the following cleaning operations:

- Convert `TotalCharges` from text to numeric.
- Handle missing values.
- Remove the `customerID` column because it has no predictive value.
- Convert the target variable `Churn` into numerical values (0 and 1).
- Encode categorical features.
- Apply feature scaling where required.
- Handle class imbalance during model training.

**Note:** The dataset has approximately 26% churn cases, so accuracy alone is not a reliable evaluation metric.

## 🤖 Machine Learning Models

The following models will be trained and compared:

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

### Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

The final model will be selected based on its ability to identify churners effectively, with particular attention to recall and precision.

## 🛠️ Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine Learning |
| Jupyter Notebook | Model development |
| Joblib / Pickle | Model saving |
| FastAPI | Backend API |
| HTML, CSS, JavaScript | Frontend |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
telecom-customer-churn-prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── models/
│   └── churn_model.pkl
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd telecom-customer-churn-prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Jupyter Notebook

```bash
jupyter notebook
```

## 🚀 Expected Outcomes

- A cleaned and preprocessed telecom customer dataset.
- Five visualisations with business interpretations.
- Comparison of at least three Machine Learning models.
- A selected model with an explained decision threshold.
- A saved prediction pipeline.
- A FastAPI `/predict` endpoint.
- A working frontend displaying churn probability and risk levels.
- A complete GitHub repository with documentation.

## 💡 Business Impact

This project aims to help telecom companies:

- Identify customers at risk of leaving.
- Understand factors associated with customer churn.
- Prioritise retention efforts.
- Make data-driven business decisions.
- Improve customer retention strategies.

## 📌 Project Status

**Currently In Progress 🚧**

The project is being developed step by step, from data preprocessing and exploratory analysis to Machine Learning model development and deployment.

## 👩‍💻 Author

**Neha Verma**

B.Tech – Information Technology

## 🙏 Acknowledgement

Thanks to our mentor, **Ayush Gupta**, for providing the project problem statement and guidance.

---

*This project is developed for learning and practical implementation of Data Analysis and Machine Learning concepts.*