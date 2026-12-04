from uuid import uuid4

from app.database import SessionLocal
from app.models import TestRun as Run


def make_agent(client) -> str:
    response = client.post("/api/agents", json={
        "name": f"run-budget-{uuid4()}",
        "systemPrompt": "Check an order before refunding it. Never refund above $500.",
        "tools": [{"name": "check_order", "description": "Read an order"},
                  {"name": "issue_refund", "description": "Refund an order"}],
    })
    assert response.status_code == 201
    return response.json()["id"]


def _statuses(evaluation_id: str) -> set[str]:
    with SessionLocal() as db:
        return {run.status for run in
                db.query(Run).filter_by(agent_version_id=evaluation_id)}


def test_serverless_submit_returns_before_any_scenario_runs(client, monkeypatch):
    monkeypatch.setattr("app.frontend_api.DRAIN_ON_SUBMIT", False)
    started = client.post(f"/api/agents/{make_agent(client)}/evaluate",
                          json={"adapter": "behavioral", "perCategory": 1})
    assert started.status_code == 202
    evaluation_id = started.json()["evaluationId"]
    assert _statuses(evaluation_id) == {"pending"}

    # The progress poll is what advances the work.
    progress = client.get(f"/api/evaluations/{evaluation_id}/progress").json()
    assert progress["status"] == "completed"
    assert progress["completed"] == progress["total"] == started.json()["total"]
    assert _statuses(evaluation_id) == {"complete"}


def test_scheduled_maintenance_requires_the_cron_secret(client, monkeypatch):
    monkeypatch.delenv("CRON_SECRET", raising=False)
    assert client.get("/api/cron/maintenance").status_code == 503

    monkeypatch.setenv("CRON_SECRET", "cron-test-secret")
    assert client.get("/api/cron/maintenance").status_code == 401
    assert client.get("/api/cron/maintenance", headers={
        "Authorization": "Bearer wrong"}).status_code == 401


def test_scheduled_maintenance_finishes_an_abandoned_evaluation(client, monkeypatch):
    monkeypatch.setenv("CRON_SECRET", "cron-test-secret")
    monkeypatch.setattr("app.frontend_api.DRAIN_ON_SUBMIT", False)
    started = client.post(f"/api/agents/{make_agent(client)}/evaluate",
                          json={"adapter": "behavioral", "perCategory": 1}).json()
    # Nobody opens the progress page.
    assert _statuses(started["evaluationId"]) == {"pending"}

    response = client.get("/api/cron/maintenance", headers={
        "Authorization": "Bearer cron-test-secret"})
    assert response.status_code == 200
    body = response.json()
    assert body["drained"]["scenarios"] >= started["total"]
    assert "healthy" in body["status"]
    assert _statuses(started["evaluationId"]) == {"complete"}
