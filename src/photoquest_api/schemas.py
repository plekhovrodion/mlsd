"""Схемы API. Лишние поля запрещены: в событие нельзя положить фото или текст."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["confirmed", "uncertain", "not_found"]
EventType = Literal["session_start", "check", "adult_mark", "model_loaded", "error"]
AdultMark = Literal["correct", "wrong_object", "object_was_there"]
ShortText = Field(default=None, max_length=64, pattern=r"^[\w .:/+-]*$")


class Event(BaseModel):
    """Техническое событие игры. Персональных данных и изображений нет."""

    model_config = ConfigDict(extra="forbid")

    event_id: UUID
    """Идентификатор события; повторная отправка не создаёт дубль."""
    session_id: UUID
    """Случайный идентификатор игровой сессии, не связан с человеком."""
    ts: datetime
    type: EventType
    task_id: str | None = ShortText
    status: Status | None = None
    reason: str | None = ShortText
    score: float | None = Field(default=None, ge=0, le=1)
    model_version: str | None = ShortText
    rule_version: str | None = ShortText
    image_size: int | None = Field(default=None, ge=32, le=1280)
    latency_ms: float | None = Field(default=None, ge=0, le=600_000)
    # Потоки WASM: без cross-origin isolation onnxruntime-web работает в одном потоке.
    threads: int | None = Field(default=None, ge=1, le=64)
    device: str | None = Field(default=None, max_length=128)
    """Семейство устройства и браузера, например «Android 14 / Chrome 131»."""
    adult_mark: AdultMark | None = None


class EventBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[Event] = Field(min_length=1)


class EventsAccepted(BaseModel):
    accepted: int
    duplicates: int
