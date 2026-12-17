FROM nginxinc/nginx-unprivileged:1.28-alpine AS frontend

COPY deploy/frontend.conf /etc/nginx/conf.d/default.conf
COPY src/web_assets/ /usr/share/nginx/html/

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD ["wget", "-q", "--spider", "http://127.0.0.1:8080/"]

FROM python:3.12-slim-bookworm AS inference

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 poppler-utils tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --user-group --no-log-init --no-create-home --home-dir /tmp --shell /usr/sbin/nologin recruitment

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt

COPY src/*.py ./src/
COPY src/storage.sql ./src/
COPY dataset.zip ./
COPY models/final_catboost.joblib ./models/
COPY outputs_min/sample_cards.json ./outputs_min/

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=45s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/healthz', timeout=2).close()"]

CMD ["python", "-m", "uvicorn", "src.web:create_container_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--lifespan", "on", "--timeout-graceful-shutdown", "20", "--no-access-log"]
