"""Application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    model_path: Path
    model_version: str

    @classmethod
    def from_environment(cls) -> "Settings":
        configured_path = Path(
            os.getenv("MODEL_PATH", "artifacts/churn_pipeline.joblib")
        )
        model_path = (
            configured_path
            if configured_path.is_absolute()
            else PROJECT_ROOT / configured_path
        )
        return cls(
            model_path=model_path,
            model_version=os.getenv("MODEL_VERSION", "1.0.0"),
        )


settings = Settings.from_environment()
