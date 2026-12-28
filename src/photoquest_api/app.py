"""HTTP API игры. Запуск: ``uvicorn photoquest_api.app:app``.

Методы:

- ``GET  /health`` — живость и готовность (база доступна, модель на месте);
- ``GET  /api/v1/tasks`` — каталог заданий;
- ``GET  /api/v1/model/manifest`` — какую модель скачать, её SHA-256 и пороги;
- ``POST /api/v1/events`` — пачка технических событий без фото;
- ``GET  /metrics`` — метрики Prometheus;
- ``GET  /models/<файл>`` — файл модели (в продакшене — CDN);
- ``GET  /`` — веб-клиент (в продакшене — CDN).
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

from photoquest_api.catalog import TASKS
from photoquest_api.schemas import EventBatch, EventsAccepted
from photoquest_api.settings import Settings
from photoquest_api.storage import EventStore
from photoquest_eval.config import TARGETS, YOLO_SETTINGS

API_VERSION = "1"


@lru_cache(maxsize=8)
def _file_digest(path: Path, mtime: float, size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(settings: Settings) -> dict:
    """Манифест модели: игра сверяет SHA-256 скачанного файла и применяет пороги."""
    thresholds = json.loads(settings.thresholds_path.read_text(encoding="utf-8"))
    model_path = settings.model_dir / settings.model_file
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    stat = model_path.stat()
    sha256 = _file_digest(model_path, stat.st_mtime, stat.st_size)
    return {
        # Версия весов из порогов + хэш файла: FP32, FP16 и INT8 одних весов различимы в событиях.
        "model_version": f"{thresholds['model_version']}+{sha256[:8]}",
        "rule_version": thresholds["rule_version"],
        "protocol": thresholds["protocol"],
        "image_size": thresholds["image_size"],
        "conf": YOLO_SETTINGS["conf"],
        "classes": list(TARGETS),
        "model": {
            "url": f"{settings.model_base_url}/{settings.model_file}",
            "sha256": sha256,
            "size_bytes": stat.st_size,
        },
        "thresholds": thresholds["rules"],
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = CollectorRegistry()
    requests_total = Counter(
        "photoquest_http_requests_total", "HTTP-запросы", ["route", "status"], registry=registry
    )
    request_seconds = Histogram(
        "photoquest_http_request_seconds",
        "Время ответа API",
        ["route"],
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
        registry=registry,
    )
    events_total = Counter(
        "photoquest_events_total", "Принятые события", ["type", "status"], registry=registry
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = EventStore(settings.database_path)
        yield
        app.state.store.close()

    app = FastAPI(
        title="Английский вокруг нас — API",
        version=API_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
    )

    @app.middleware("http")
    async def limits_and_metrics(request: Request, call_next):
        started = time.perf_counter()
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None:
                return JSONResponse({"detail": "Нужен Content-Length"}, status_code=411)
            if int(length) > settings.max_body_bytes:
                return JSONResponse({"detail": "Слишком большой запрос"}, status_code=413)
        response = await call_next(request)
        # Изоляция страницы включает многопоточный WASM в onnxruntime-web.
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        route = request.scope.get("route")
        name = getattr(route, "path", None) or (
            "/models" if request.url.path.startswith("/models/") else "other"
        )
        request_seconds.labels(name).observe(time.perf_counter() - started)
        requests_total.labels(name, str(response.status_code)).inc()
        return response

    @app.get("/health")
    def health() -> dict:
        model_ready = (settings.model_dir / settings.model_file).is_file()
        database_ready = app.state.store.ping()
        if not (model_ready and database_ready):
            raise HTTPException(503, {"model": model_ready, "database": database_ready})
        return {"status": "ok", "model": settings.model_file}

    @app.get("/api/v1/tasks")
    def tasks(enabled_only: bool = True) -> dict:
        items = [task.as_dict() for task in TASKS if task.enabled or not enabled_only]
        return {"tasks": items}

    @app.get("/api/v1/model/manifest")
    def manifest(response: Response) -> dict:
        try:
            payload = build_manifest(settings)
        except FileNotFoundError as error:
            raise HTTPException(503, "Модель не найдена") from error
        response.headers["Cache-Control"] = "public, max-age=300"
        return payload

    @app.post("/api/v1/events", status_code=202)
    def events(batch: EventBatch) -> EventsAccepted:
        if len(batch.events) > settings.max_events_per_request:
            raise HTTPException(413, f"Не больше {settings.max_events_per_request} событий")
        accepted = app.state.store.add(batch.events)
        for event in batch.events:
            events_total.labels(event.type, event.status or "").inc()
        return EventsAccepted(accepted=accepted, duplicates=len(batch.events) - accepted)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    if settings.model_dir.is_dir():
        app.mount("/models", ImmutableStatic(directory=settings.model_dir), name="models")
    if settings.web_dir is not None and settings.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app


class ImmutableStatic(StaticFiles):
    """Файлы модели версионированы по имени, поэтому их можно кэшировать навсегда."""

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


app = create_app()
