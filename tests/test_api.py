import hashlib
import json
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from photoquest_api.app import create_app  # noqa: E402
from photoquest_api.settings import Settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = ROOT / "reports/hw3/kaggle_eval_v3/thresholds_yolo11s_hardneg_640.json"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx-bytes")
    thresholds = tmp_path / "thresholds.json"
    shutil.copy(THRESHOLDS, thresholds)
    return Settings(
        model_dir=model_dir,
        model_file="model.onnx",
        thresholds_path=thresholds,
        model_base_url="/models",
        database_path=tmp_path / "events.sqlite3",
        web_dir=None,
    )


@pytest.fixture()
def client(settings: Settings):
    with TestClient(create_app(settings)) as client:
        yield client


def event(**overrides) -> dict:
    payload = {
        "event_id": str(uuid.uuid4()),
        "session_id": str(uuid.uuid4()),
        "ts": "2026-12-09T12:00:00Z",
        "type": "check",
        "task_id": "find-banana",
        "status": "confirmed",
        "score": 0.42,
        "model_version": "yolo11s_hardneg-bbc182a62da4",
        "rule_version": "hw3-r1",
        "image_size": 640,
        "latency_ms": 350.5,
        "device": "Android 14 / Chrome 131",
        "threads": 4,
    }
    payload.update(overrides)
    return payload


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_fails_without_model(settings):
    (settings.model_dir / settings.model_file).unlink()
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/api/v1/model/manifest").status_code == 503


def test_tasks_exclude_disabled_by_default(client):
    enabled = client.get("/api/v1/tasks").json()["tasks"]
    every = client.get("/api/v1/tasks", params={"enabled_only": False}).json()["tasks"]
    assert len(every) == 10
    assert {task["target"] for task in every} - {task["target"] for task in enabled} == {
        "vase",
        "backpack",
        "tv",
    }


def test_manifest_has_hash_and_thresholds(client):
    manifest = client.get("/api/v1/model/manifest").json()
    assert manifest["model"]["url"] == "/models/model.onnx"
    sha256 = hashlib.sha256(b"onnx-bytes").hexdigest()
    assert manifest["model"]["sha256"] == sha256
    # Сжатые версии одних весов различаются по хэшу файла в model_version.
    assert manifest["model_version"].endswith(f"+{sha256[:8]}")
    assert manifest["model"]["size_bytes"] == len(b"onnx-bytes")
    assert manifest["image_size"] == 640
    assert set(manifest["thresholds"]) == set(manifest["classes"])
    expected = json.loads(THRESHOLDS.read_text())["rules"]["banana"]["high"]
    assert manifest["thresholds"]["banana"]["high"] == pytest.approx(expected)


def test_model_file_served_with_immutable_cache(client):
    response = client.get("/models/model.onnx")
    assert response.status_code == 200
    assert response.content == b"onnx-bytes"
    assert "immutable" in response.headers["cache-control"]


def test_events_are_stored_once(client):
    batch = {"events": [event(), event(type="adult_mark", status=None, adult_mark="correct")]}
    first = client.post("/api/v1/events", json=batch)
    assert first.status_code == 202
    assert first.json() == {"accepted": 2, "duplicates": 0}
    again = client.post("/api/v1/events", json=batch)
    assert again.json() == {"accepted": 0, "duplicates": 2}
    assert client.app.state.store.count() == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"image": "data:image/jpeg;base64,AAAA"},  # фото не принимаем
        {"status": "maybe"},
        {"score": 1.5},
        {"task_id": "x" * 65},
        {"reason": "<script>"},
    ],
)
def test_events_reject_bad_payload(client, bad):
    response = client.post("/api/v1/events", json={"events": [event(**bad)]})
    assert response.status_code == 422


def test_events_limits(client, settings):
    too_many = {"events": [event() for _ in range(settings.max_events_per_request + 1)]}
    assert client.post("/api/v1/events", json=too_many).status_code == 413
    huge = b"{" + b" " * (settings.max_body_bytes + 1) + b"}"
    response = client.post(
        "/api/v1/events", content=huge, headers={"content-type": "application/json"}
    )
    assert response.status_code == 413


def test_metrics_count_requests(client):
    client.get("/api/v1/tasks")
    client.post("/api/v1/events", json={"events": [event()]})
    text = client.get("/metrics").text
    assert 'photoquest_http_requests_total{route="/api/v1/tasks",status="200"}' in text
    assert 'photoquest_events_total{status="confirmed",type="check"}' in text


def test_store_adds_new_columns_to_old_database(tmp_path):
    import sqlite3

    from photoquest_api.storage import EventStore

    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE events (event_id TEXT PRIMARY KEY, session_id TEXT)")
    store = EventStore(path)
    columns = {row[1] for row in store._connection.execute("PRAGMA table_info(events)")}
    store.close()
    assert {"task_id", "threads", "adult_mark"} <= columns
