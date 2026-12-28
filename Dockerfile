# Образы nginx и backend игры «Английский вокруг нас».
# Сборка onnxruntime-web для веб-клиента берётся из npm на первом этапе.

FROM node:22-slim AS web-vendor
WORKDIR /build/bench
COPY bench/package.json bench/package-lock.json bench/copy-vendor.mjs ./
RUN npm ci --omit=dev --ignore-scripts --no-audit --no-fund && node copy-vendor.mjs

FROM nginx:1.27-alpine AS edge
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY web /srv/web
COPY --from=web-vendor /build/web/vendor /srv/web/vendor

FROM python:3.11-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PHOTOQUEST_MODEL_DIR=/models \
    PHOTOQUEST_WEB_DIR=/app/web \
    PHOTOQUEST_DB=/data/events.sqlite3 \
    WEB_CONCURRENCY=2
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[service]"
COPY reports/hw3/kaggle_eval_v3/thresholds_*.json ./thresholds/
COPY web ./web
COPY --from=web-vendor /build/web/vendor ./web/vendor
RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c \
    "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["sh", "-c", "uvicorn photoquest_api.app:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY} --no-access-log"]
