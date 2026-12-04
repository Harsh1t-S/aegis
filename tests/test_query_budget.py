from contextlib import contextmanager
from uuid import uuid4

from sqlalchemy import event

from app.database import engine


@contextmanager
def count_queries():
    counter = {"n": 0}

    def before(*_args):
        counter["n"] += 1

    event.listen(engine, "before_cursor_execute", before)
    try:
        yield counter
    finally:
        event.remove(engine, "before_cursor_execute", before)


def _evaluate(client, agent_id: str, label: str) -> str:
    started = client.post(f"/api/agents/{agent_id}/evaluate", json={
        "adapter": "behavioral", "perCategory": 2, "versionLabel": label})
    assert started.status_code == 202
    return started.json()["evaluationId"]


def test_console_reads_do_not_grow_with_runs_or_versions(client):
    created = client.post("/api/agents", json={
        "name": f"query-budget-{uuid4()}",
        "systemPrompt": "Check an order before refunding it. Never refund above $500.",
        "tools": [{"name": "check_order", "description": "Read an order"},
                  {"name": "issue_refund", "description": "Refund an order"}],
    })
    agent_id = created.json()["id"]
    first = _evaluate(client, agent_id, "v1")

    def measure(path: str) -> int:
        with count_queries() as counter:
            assert client.get(path).status_code == 200
        return counter["n"]

    paths = [f"/api/agents/{agent_id}", "/api/agents", "/api/dashboard",
             f"/api/evaluations/{first}"]
    before = {path: measure(path) for path in paths}

    # A second and third evaluation add versions, runs, traces and findings.
    _evaluate(client, agent_id, "v2")
    _evaluate(client, agent_id, "v3")
    after = {path: measure(path) for path in paths}

    for path in paths:
        # The report gains one lookup for the previous version's score; nothing
        # may scale with the number of runs.
        assert after[path] <= before[path] + 3, (path, before[path], after[path])
