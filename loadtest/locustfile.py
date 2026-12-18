"""Нагрузочный тест backend игры.

Модель в тесте не скачивается: её раздаёт CDN (в стенде — nginx), а при повторном
запуске игры — кэш устройства. Backend получает три вида запросов: каталог заданий,
манифест модели и пачки событий без фото (по 10, как отправляет web/app.js).

Реальная сессия шлёт пачку раз в ~20–30 с, поэтому локальный генератор в реальном
темпе не довёл бы сервис до предела. Здесь каждый виртуальный пользователь делает
~1 запрос в секунду, а пересчёт RPS в число одновременных игровых сессий —
в design doc, раздел 4.3. Ступени (``StepLoad``) растят число пользователей,
пока p95 не выйдет за SLA. Запуск::

    locust -f loadtest/locustfile.py --host http://localhost:8088 --headless \\
        --processes 4 --csv bench/results/raw/locust --csv-full-history
"""

from __future__ import annotations

import os
import random
import uuid
from datetime import UTC, datetime

from locust import FastHttpUser, LoadTestShape, between, task

TASKS = [
    "find-laptop",
    "find-keyboard",
    "find-banana",
    "find-bottle",
    "find-phone",
    "find-clock",
    "find-plant",
]
STATUSES = ["confirmed"] * 6 + ["uncertain"] * 2 + ["not_found"] * 2
BATCH = 10


def now() -> str:
    return datetime.now(UTC).isoformat()


class Player(FastHttpUser):
    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        self.session_id = str(uuid.uuid4())
        manifest = self.client.get("/api/v1/model/manifest", name="GET /api/v1/model/manifest")
        self.model_version = manifest.json()["model_version"] if manifest.ok else "unknown"

    def event(self, type_: str, **fields) -> dict:
        return {
            "event_id": str(uuid.uuid4()),
            "session_id": self.session_id,
            "ts": now(),
            "type": type_,
            "model_version": self.model_version,
            "rule_version": "hw3-r1",
            "image_size": 640,
            "device": "Android 14 / Chrome 131",
            **fields,
        }

    @task(10)
    def send_events(self) -> None:
        events = []
        for _ in range(BATCH):
            status = random.choice(STATUSES)
            if random.random() < 0.2:
                events.append(self.event("adult_mark", status=status, adult_mark="correct"))
            else:
                events.append(
                    self.event(
                        "check",
                        task_id=random.choice(TASKS),
                        status=status,
                        score=random.random(),
                        latency_ms=random.uniform(150, 1500),
                    )
                )
        self.client.post("/api/v1/events", json={"events": events}, name="POST /api/v1/events")

    @task(3)
    def open_catalog(self) -> None:
        self.client.get("/api/v1/tasks", name="GET /api/v1/tasks")

    @task(1)
    def open_manifest(self) -> None:
        self.client.get("/api/v1/model/manifest", name="GET /api/v1/model/manifest")


class StepLoad(LoadTestShape):
    """Ступени по числу пользователей; каждая держится STEP_SECONDS секунд."""

    steps = [int(x) for x in os.environ.get("STEPS", "50,100,200,400,600,800,1200").split(",")]
    step_seconds = int(os.environ.get("STEP_SECONDS", "60"))

    def tick(self):
        index = int(self.get_run_time() // self.step_seconds)
        if index >= len(self.steps):
            return None
        users = self.steps[index]
        return users, max(20, users // 5)
