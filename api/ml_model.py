"""Loading and inference for the persisted churn pipeline."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .schemas import CustomerFeatures


class MLModel:
    """Thread-safe, lazy loader for a scikit-learn prediction pipeline."""

    def __init__(self, model_path: Path, model_version: str) -> None:
        self.model_path = model_path
        self.model_version = model_version
        self._pipeline: Any | None = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        """Load the model once and validate its basic inference interface."""
        if self._pipeline is not None:
            return

        with self._load_lock:
            if self._pipeline is not None:
                return
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Model artifact was not found at {self.model_path}. "
                    "Run scripts/train_model.py first."
                )
            pipeline = joblib.load(self.model_path)
            if not hasattr(pipeline, "predict"):
                raise TypeError("The model artifact does not provide predict().")
            self._pipeline = pipeline

    def predict(self, customer: CustomerFeatures) -> dict[str, object]:
        """Return the prediction and probability for a single customer."""
        self.load()
        frame = pd.DataFrame([customer.to_model_record()])
        prediction = int(self._pipeline.predict(frame)[0])

        probability = float(prediction)
        if hasattr(self._pipeline, "predict_proba"):
            probabilities = self._pipeline.predict_proba(frame)[0]
            classes = list(getattr(self._pipeline, "classes_", []))
            positive_index = classes.index(1) if 1 in classes else -1
            probability = float(probabilities[positive_index])

        return {
            "churn_prediction": bool(prediction),
            "churn_label": "Churn" if prediction else "No Churn",
            "churn_probability": probability,
            "model_version": self.model_version,
        }
