"""FastAPI routes for health checks and churn predictions."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, status

from .config import Settings, settings
from .ml_model import MLModel
from .schemas import CustomerFeatures, HealthResponse, PredictionResponse


logger = logging.getLogger(__name__)


def create_app(runtime_settings: Settings | None = None) -> FastAPI:
    """Build the application, optionally with test-specific settings."""
    configured_settings = runtime_settings or settings
    model = MLModel(
        model_path=configured_settings.model_path,
        model_version=configured_settings.model_version,
    )

    application = FastAPI(
        title="Telecom Customer Churn API",
        version=configured_settings.model_version,
        description="Predict whether a telecom customer is likely to churn.",
    )
    application.state.model = model

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        try:
            model.load()
        except Exception:
            logger.exception("Health check could not load the model")
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                model_version=configured_settings.model_version,
            )

        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_version=configured_settings.model_version,
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        tags=["predictions"],
    )
    def predict(customer: CustomerFeatures) -> PredictionResponse:
        try:
            return PredictionResponse(**model.predict(customer))
        except Exception as error:
            logger.exception("Prediction failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction service is temporarily unavailable.",
            ) from error

    return application


app = create_app()
