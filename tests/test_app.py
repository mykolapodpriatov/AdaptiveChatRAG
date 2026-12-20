"""Tests for the FastAPI admin panel (``app.py``).

Uses FastAPI's ``TestClient`` so the suite does not need Streamlit or a
Telegram token. The autouse in-memory DB fixture in ``conftest.py`` binds
``SessionLocal`` before each request, so ``get_db`` hits the same throwaway
SQLite database as the rest of the suite.
"""
import pytest
from fastapi.testclient import TestClient

from app import app
from feedback import save_feedback
from ranking import DEMOTION_CEILING, OVERFETCH_FACTOR, PENALTY_HALF_LIFE_DAYS

ADMIN_KEY = "test-admin-key"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", ADMIN_KEY)
    return TestClient(app)


@pytest.fixture
def auth_headers():
    return {"X-API-Key": ADMIN_KEY}


def test_root_is_unauthenticated(client):
    response = client.get("/")
    assert response.status_code == 200


def test_panel_imports_when_the_telegram_token_is_unset(monkeypatch):
    """The FastAPI import path does not read a Telegram token."""
    import importlib

    import app as app_module

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_TOKEN", raising=False)
    reloaded = importlib.reload(app_module)
    response = TestClient(reloaded.app).get("/")
    assert response.status_code == 200


def test_stats_missing_key_is_401(client):
    response = client.get("/stats/feedback")
    assert response.status_code == 401


def test_stats_wrong_key_is_401(client):
    response = client.get("/stats/feedback", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_stats_correct_key_is_200(client, auth_headers):
    response = client.get("/stats/feedback", headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["total_feedback"] == 0


def test_ranking_status_missing_key_is_401(client):
    response = client.get("/stats/ranking")
    assert response.status_code == 401


def test_ranking_status_locks_the_live_knobs(client, auth_headers):
    response = client.get("/stats/ranking", headers=auth_headers)
    assert response.status_code == 200
    assert response.json() == {
        "demotion_ceiling": DEMOTION_CEILING,
        "half_life_days": PENALTY_HALF_LIFE_DAYS,
        "overfetch_factor": OVERFETCH_FACTOR,
    }


def test_history_missing_key_is_401(client):
    response = client.get("/history/session-1")
    assert response.status_code == 401


def test_history_wrong_key_is_401(client):
    response = client.get("/history/session-1", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_history_correct_key_is_200(client, auth_headers):
    response = client.get("/history/session-1", headers=auth_headers)
    assert response.status_code == 200
    assert response.json() == []


def test_feedback_csv_missing_key_is_401(client):
    response = client.get("/feedback.csv")
    assert response.status_code == 401


def test_feedback_csv_wrong_key_is_401(client):
    response = client.get("/feedback.csv", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_feedback_csv_empty_db_is_header_only(client, auth_headers):
    response = client.get("/feedback.csv", headers=auth_headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = [line for line in response.text.splitlines() if line]
    assert lines == ["history_id,user_id,is_positive,correction,document_ids,created_at"]


def test_feedback_csv_includes_saved_row(client, auth_headers):
    save_feedback(
        chat_id=42,
        user_id="user-1",
        is_positive=True,
        correction="",
        document_ids=["doc-1", "doc-2"],
    )

    response = client.get("/feedback.csv", headers=auth_headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")

    lines = [line for line in response.text.splitlines() if line]
    assert lines[0] == "history_id,user_id,is_positive,correction,document_ids,created_at"
    assert len(lines) == 2
    assert "42" in lines[1]
    assert "user-1" in lines[1]
    assert "doc-1,doc-2" in lines[1]
