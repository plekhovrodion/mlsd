"""Хранилище событий на SQLite.

Для пилота на 10–15 семей этого достаточно. В продакшене таблица переезжает в
управляемую Postgres без изменения схемы (design doc, раздел 4.2).
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from uuid import UUID

from photoquest_api.schemas import Event

COLUMNS = (
    "event_id",
    "session_id",
    "ts",
    "type",
    "task_id",
    "status",
    "reason",
    "score",
    "model_version",
    "rule_version",
    "image_size",
    "latency_ms",
    "threads",
    "device",
    "adult_mark",
)

TYPES = {"score": "REAL", "latency_ms": "REAL", "image_size": "INTEGER", "threads": "INTEGER"}
_TYPED = ", ".join(f"{name} {TYPES.get(name, 'TEXT')}" for name in COLUMNS[1:])
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    {_TYPED},
    received_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""
INDEXES = """
CREATE INDEX IF NOT EXISTS events_session ON events (session_id);
CREATE INDEX IF NOT EXISTS events_task_status ON events (task_id, status);
"""


def _column_value(value: object) -> object:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


class EventStore:
    """Потокобезопасная запись событий: одно соединение и блокировка на запись."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        # Несколько воркеров uvicorn пишут в один файл: ждём блокировку, а не падаем.
        self._connection.execute("PRAGMA busy_timeout=5000")
        self._connection.executescript(SCHEMA)
        # Новые поля событий добавляются в уже созданную базу без пересоздания таблицы.
        existing = {row[1] for row in self._connection.execute("PRAGMA table_info(events)")}
        for name in COLUMNS:
            if name not in existing:
                self._connection.execute(
                    f"ALTER TABLE events ADD COLUMN {name} {TYPES.get(name, 'TEXT')}"
                )
        self._connection.executescript(INDEXES)

    def add(self, events: Sequence[Event]) -> int:
        """Записывает события и возвращает число новых; повторы по event_id пропускаются."""
        rows = [tuple(_column_value(getattr(event, name)) for name in COLUMNS) for event in events]
        placeholders = ", ".join("?" for _ in COLUMNS)
        with self._lock:
            before = self._connection.total_changes
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.executemany(
                    f"INSERT OR IGNORE INTO events ({', '.join(COLUMNS)}) VALUES ({placeholders})",
                    rows,
                )
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            self._connection.execute("COMMIT")
            return self._connection.total_changes - before

    def count(self) -> int:
        with self._lock:
            return self._connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def ping(self) -> bool:
        with self._lock:
            return self._connection.execute("SELECT 1").fetchone()[0] == 1

    def close(self) -> None:
        with self._lock:
            self._connection.close()
