"""Request and response schemas for the churn API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


YesNo = Literal["Yes", "No"]
InternetService = Literal["DSL", "Fiber optic", "No"]
MultipleLines = Literal["No", "Yes", "No phone service"]
InternetAddOn = Literal["No", "Yes", "No internet service"]
Contract = Literal["Month-to-month", "One year", "Two year"]
PaymentMethod = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class CustomerFeatures(BaseModel):
    """Raw customer attributes used by the trained preprocessing pipeline.

    The JSON names deliberately match the source telecom dataset so callers do
    not have to reproduce the pipeline's internal encoded columns.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    gender: Literal["Female", "Male"]
    senior_citizen: Literal[0, 1] = Field(alias="SeniorCitizen")
    partner: YesNo = Field(alias="Partner")
    dependents: YesNo = Field(alias="Dependents")
    tenure: int = Field(ge=0, le=72)
    phone_service: YesNo = Field(alias="PhoneService")
    multiple_lines: MultipleLines = Field(alias="MultipleLines")
    internet_service: InternetService = Field(alias="InternetService")
    online_security: InternetAddOn = Field(alias="OnlineSecurity")
    online_backup: InternetAddOn = Field(alias="OnlineBackup")
    device_protection: InternetAddOn = Field(alias="DeviceProtection")
    tech_support: InternetAddOn = Field(alias="TechSupport")
    streaming_tv: InternetAddOn = Field(alias="StreamingTV")
    streaming_movies: InternetAddOn = Field(alias="StreamingMovies")
    contract: Contract = Field(alias="Contract")
    paperless_billing: YesNo = Field(alias="PaperlessBilling")
    payment_method: PaymentMethod = Field(alias="PaymentMethod")
    monthly_charges: float = Field(ge=0, alias="MonthlyCharges")
    total_charges: float = Field(ge=0, alias="TotalCharges")

    def to_model_record(self) -> dict[str, object]:
        """Return one record with the column names used during training."""
        return self.model_dump(by_alias=True)


class PredictionResponse(BaseModel):
    churn_prediction: bool
    churn_label: Literal["Churn", "No Churn"]
    churn_probability: float = Field(ge=0, le=1)
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
