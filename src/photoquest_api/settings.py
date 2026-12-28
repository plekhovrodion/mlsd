"""Настройки сервиса из переменных окружения."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    """Папка с файлами ONNX; в продакшене их раздаёт CDN, локально — сам сервис."""
    model_file: str
    """Имя файла модели, которую получает игра."""
    thresholds_path: Path
    """Пороги этой модели: ``thresholds_<model>_<size>.json`` из оценки."""
    model_base_url: str
    """Префикс ссылки на модель: ``/models`` локально или адрес CDN."""
    database_path: Path
    """SQLite с событиями. В продакшене — управляемая Postgres (design doc, раздел 4.2)."""
    web_dir: Path | None
    """Статика веб-клиента; ``None`` — не раздавать (в продакшене её раздаёт CDN)."""
    max_body_bytes: int = 64 * 1024
    max_events_per_request: int = 50

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        web_dir = env("PHOTOQUEST_WEB_DIR", str(ROOT / "web"))
        return cls(
            model_dir=Path(env("PHOTOQUEST_MODEL_DIR", str(ROOT / "models"))),
            model_file=env("PHOTOQUEST_MODEL_FILE", "yolo11s_hardneg_640.onnx"),
            thresholds_path=Path(
                env(
                    "PHOTOQUEST_THRESHOLDS",
                    str(ROOT / "reports/hw3/kaggle_eval_v3/thresholds_yolo11s_hardneg_640.json"),
                )
            ),
            model_base_url=env("PHOTOQUEST_MODEL_BASE_URL", "/models").rstrip("/"),
            database_path=Path(env("PHOTOQUEST_DB", str(ROOT / "data/events.sqlite3"))),
            web_dir=Path(web_dir) if web_dir else None,
        )
