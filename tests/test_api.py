"""API + task tests. The model is mocked, so no 2.3GB download is required."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main, tasks
from app.schemas import JobStatus


@pytest.fixture()
def client():
    return TestClient(main.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_post_transcribe_enqueues(client, monkeypatch):
    monkeypatch.setattr(
        main.transcribe_audio,
        "delay",
        lambda url, language=None: SimpleNamespace(id="job-123"),
    )
    resp = client.post("/transcribe", json={"url": "https://example.com/a.webm"})
    assert resp.status_code == 202
    body = resp.json()
    assert body == {"job_id": "job-123", "status": JobStatus.queued}


@pytest.mark.parametrize(
    "state,result,expected_status,expected_field",
    [
        ("PENDING", None, JobStatus.queued, None),
        ("STARTED", None, JobStatus.processing, None),
        ("SUCCESS", {"transcript": "नमस्ते", "filename": "a.webm"}, JobStatus.done, "transcript"),
        ("FAILURE", RuntimeError("boom"), JobStatus.error, "error"),
    ],
)
def test_job_status_mapping(client, monkeypatch, state, result, expected_status, expected_field):
    fake = SimpleNamespace(state=state, result=result)
    monkeypatch.setattr(main.celery_app, "AsyncResult", lambda job_id: fake)

    resp = client.get("/jobs/job-123")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == expected_status
    if expected_field == "transcript":
        assert body["transcript"] == "नमस्ते"
        assert body["filename"] == "a.webm"
    elif expected_field == "error":
        assert "boom" in body["error"]


def test_task_pipeline_runs_and_offloads(monkeypatch):
    calls = {"cleanup": [], "offload": 0}

    monkeypatch.setattr(tasks.audio, "download_audio", lambda url: Path("/tmp/a.webm"))
    monkeypatch.setattr(tasks.audio, "convert_to_wav", lambda p: Path("/tmp/a.wav"))
    monkeypatch.setattr(tasks.model, "transcribe", lambda p: "hello world")
    monkeypatch.setattr(tasks.audio, "cleanup", lambda *paths: calls["cleanup"].extend(paths))
    monkeypatch.setattr(
        tasks.model, "maybe_offload", lambda: calls.__setitem__("offload", calls["offload"] + 1)
    )

    out = tasks.transcribe_audio.run("https://example.com/TKT-1.webm")

    assert out == {"transcript": "hello world", "filename": "TKT-1.webm"}
    assert Path("/tmp/a.webm") in calls["cleanup"]
    assert Path("/tmp/a.wav") in calls["cleanup"]
    assert calls["offload"] == 1


def test_task_offloads_even_on_failure(monkeypatch):
    calls = {"offload": 0}

    def _boom(url):
        raise RuntimeError("download failed")

    monkeypatch.setattr(tasks.audio, "download_audio", _boom)
    monkeypatch.setattr(tasks.audio, "cleanup", lambda *paths: None)
    monkeypatch.setattr(
        tasks.model, "maybe_offload", lambda: calls.__setitem__("offload", calls["offload"] + 1)
    )

    with pytest.raises(RuntimeError, match="download failed"):
        tasks.transcribe_audio.run("https://example.com/bad.webm")
    assert calls["offload"] == 1  # offloaded in finally
