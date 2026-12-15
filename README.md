# Telecom-customer-churn-prediction

**Machine Learning | Predictive Analytics | Customer Retention**

A data-driven Machine Learning project focused on analysing customer behaviour and predicting customer churn in the telecommunications industry.

---

## 1. Project Overview

Customer retention is an important factor in the growth and success of telecommunications companies. Understanding why customers discontinue services can help businesses make better decisions and improve customer relationships.

This project focuses on developing a Machine Learning-based customer churn prediction system using historical telecom customer data.

The system analyses customer demographics, service subscriptions, contract information and billing patterns to identify customers who are more likely to discontinue their services.

The project combines Exploratory Data Analysis, predictive modelling and application development to demonstrate how Machine Learning can support data-driven customer retention strategies.

## 2. Problem Statement

Telecommunication companies frequently face customer churn, resulting in revenue loss and increased customer acquisition costs.

Traditional approaches to identifying dissatisfied customers may not effectively capture complex patterns in customer behaviour.

The objective of this project is to develop a predictive model that identifies customers at risk of churn, evaluates the factors associated with their decisions and provides insights that can support proactive customer retention.

## 3. Project Objectives

- Perform data exploration and statistical analysis of telecom customer information.
- Identify patterns and factors associated with customer churn.
- Clean and preprocess the dataset for predictive modelling.
- Develop meaningful business insights through data visualisation.
- Train and compare multiple Machine Learning classification algorithms.
- Evaluate model performance using appropriate classification metrics.
- Determine a suitable prediction threshold.
- Develop a REST API for real-time churn predictions.
- Build a user-friendly interface for customer risk assessment.

## 4. Dataset Description

**Dataset:** Telco Customer Churn

**Source:** [Kaggle – Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Attribute | Description |
|---|---|
| Total Records | 7,043 |
| Total Features | 21 |
| Data Format | CSV |
| Target Variable | Churn |
| ML Task | Binary Classification |

The dataset contains customer demographics, account information, subscribed services, contract details and billing information.

### Key Features

- **Customer Information:** Gender, Senior Citizen and Dependents.
- **Account Information:** Tenure, Contract and Payment Method.
- **Service Information:** Internet Service, Online Security and Tech Support.
- **Billing Information:** Monthly Charges and Total Charges.
- **Target Variable:** Churn (Yes/No).

## 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis will be performed to understand customer characteristics and discover patterns associated with churn.

The analysis addresses five key business questions:

| No. | Business Question | Analysis |
|---|---|---|
| 1 | What is the overall customer churn rate? | Churn distribution |
| 2 | Which contract type has the highest churn rate? | Contract-wise churn analysis |
| 3 | How does customer tenure relate to churn? | Tenure distribution |
| 4 | What is the relationship between monthly charges and churn? | Billing analysis |
| 5 | How does internet service type relate to churn? | Service-wise churn analysis |

Visualisations will be developed using Matplotlib and Seaborn to communicate findings effectively.

## 6. Data Preprocessing

The following preprocessing techniques will be applied:

- Data quality assessment and missing value treatment.
- Conversion of `TotalCharges` into numerical format.
- Removal of irrelevant features such as `customerID`.
- Encoding of categorical variables.
- Scaling of numerical features where appropriate.
- Training and testing data separation.
- Appropriate handling of class imbalance.
- Prevention of data leakage through preprocessing pipelines.

## 7. Machine Learning Approach

The project will evaluate the following classification algorithms:

**1. Logistic Regression**

A statistical classification algorithm used as a baseline model for churn prediction.

**2. Random Forest Classifier**

An ensemble learning algorithm that combines multiple decision trees to identify complex relationships in customer data.

**3. Gradient Boosting Classifier**

An ensemble technique that builds models sequentially to improve predictive performance.

### Model Evaluation Metrics

Model performance will be assessed using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

Particular attention will be given to recall and precision to balance the identification of potential churners against unnecessary retention interventions.

The final model will be selected based on its overall predictive performance and business suitability.

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Development Environment | Jupyter Notebook, VS Code |
| Model Persistence | Joblib |
| Backend Framework | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Version Control | Git, GitHub |

## 9. Project Architecture

The application follows a modular structure separating data analysis, model development, backend services and frontend components.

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

## 10. Installation and Execution

### Prerequisites

- Python 3.10 or later
- Git
- Visual Studio Code

### Step 1: Clone the repository

```bash
git clone https://github.com/NehaVerma-coder/Telecom-customer-churn-prediction.git
```

### Step 2: Navigate to the project directory

```bash
cd telecom-customer-churn-prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook
```

Follow the notebook instructions to perform data analysis and model development.

## 11. Application Features

The planned application will provide:

- Customer information input.
- Automated churn prediction.
- Predicted churn probability.
- Customer risk classification.
- API-based prediction processing.
- A simple and accessible user interface.

## 12. Expected Business Impact

The project aims to demonstrate how predictive analytics can help telecommunications businesses:

- Identify customers with a higher likelihood of churn.
- Understand customer behaviour and churn-related factors.
- Prioritise customer retention activities.
- Make informed, data-driven decisions.
- Improve customer retention planning.

## 13. Future Enhancements

Potential improvements include:

- Model explainability using SHAP.
- Hyperparameter optimisation.
- Interactive analytics dashboard.
- Customer segmentation.
- Cloud-based application deployment.
- Continuous model monitoring and performance evaluation.

## 14. Project Status

**Development Status: In Progress**

The project covers the complete Machine Learning workflow, from dataset preparation and exploratory analysis to predictive model development and application deployment.

Implementation results, model evaluation scores and application screenshots will be added as development progresses.

## 15. Author

**Neha Verma**

B.Tech | Information Technology

Machine Learning & Data Analytics Enthusiast

## 16. Acknowledgement

I would like to thank Ayush Gupta for providing the project guidance and problem statement.

I also acknowledge the contributors of the Telco Customer Churn dataset for making the data available for educational and analytical purposes.

---

*Developed as an academic Machine Learning project to explore practical applications of predictive analytics in the telecommunications industry.*
