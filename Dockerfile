FROM python:3.10-slim

LABEL maintainer="Garima Patel <patelgarima268@gmail.com>"
LABEL description="Predictive Supply Chain Intelligence Platform"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl default-jdk-headless \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN mkdir -p data/raw data/processed data/models logs

ENV PYTHONPATH=/app
ENV JAVA_HOME=/usr/lib/jvm/default-java

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8001/health || exit 1

EXPOSE 8001

CMD ["uvicorn", "src.deployment.serving:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "4"]
