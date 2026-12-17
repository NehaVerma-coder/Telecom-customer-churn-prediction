from fastapi.testclient import TestClient

from api.app import app


CLIENT = TestClient(app)
CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


def test_predict_returns_churn_probability() -> None:
    response = CLIENT.post("/predict", json=CUSTOMER)

    assert response.status_code == 200
    payload = response.json()
    assert payload["churn_prediction"] in (True, False)
    assert payload["churn_label"] in ("Churn", "No Churn")
    assert 0 <= payload["churn_probability"] <= 1
    assert payload["model_version"] == "1.0.0"


def test_predict_rejects_invalid_category() -> None:
    invalid_customer = {**CUSTOMER, "Contract": "Weekly"}

    response = CLIENT.post("/predict", json=invalid_customer)

    assert response.status_code == 422
