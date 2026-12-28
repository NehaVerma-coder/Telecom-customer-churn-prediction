# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN useradd --create-home --shell /bin/sh appuser

FROM base AS api
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=appuser:appuser api ./api
COPY --chown=appuser:appuser artifacts ./artifacts

ENV MODEL_PATH=artifacts/churn_pipeline.joblib \
    MODEL_VERSION=1.0.0

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM api AS dashboard
USER root
COPY requirements-dashboard.txt .
RUN pip install -r requirements-dashboard.txt

COPY --chown=appuser:appuser app.py ./app.py
COPY --chown=appuser:appuser preprocess/data/processed_data_with_churn.csv ./preprocess/data/processed_data_with_churn.csv

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
