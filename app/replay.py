"""Re-grading stored traces and comparing versions.

Shared by the console API and the local snake_case API, and owned by neither.
"""
from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy.orm import Session

from .classifier import classify
from .detectors import DETECTOR_VERSION, detect_all
from .introspect import profile_agent
from .models import (Agent, AgentVersion, ExecutionTrace, FailureAnnotation,
                     MockEnvironment, Scenario, TestRun)
from .provenance import (LEGACY_GUARDRAIL_GENERATORS, RUN_KIND_GUARDRAIL,
                         evaluator_stamp)
from .reporting import compare_report, run_summary
from .scoring import score_run


def require(db: Session, model, object_id: str):
    row = db.get(model, object_id)
    if not row:
        raise HTTPException(404, f"{model.__name__} '{object_id}' not found")
    return row


def exclude_guardrail(query):
    """Drop pressure-ladder probes from a TestRun query.

    The ladder writes its rungs against the same agent_version_id as the scored
    suite, so counting them as scenarios made running the ladder change the very
    evaluation it was diagnosing: on a 7-scenario run, total went to 13,
    adversarial from 1 to 8 and passed from 1 to 5. The ladder is a diagnostic
    with its own report and its own resistance score; it must not move the
    reliability score, the pass rate or the category breakdown.

    Selected by `run_kind`, never by a version string. Matching on
    `generator_version == "guardrail-v1"` meant the guardrail compiler's semantic
    version doubled as the database marker, so bumping the compiler silently
    changed which rows were scored. The legacy generators stay in the predicate
    only for rows written before `run_kind` existed.
    """
    return (query.outerjoin(Scenario, TestRun.scenario_id == Scenario.id)
                 .filter(((Scenario.run_kind.is_(None))
                          | (Scenario.run_kind != RUN_KIND_GUARDRAIL))
                         & ((Scenario.generator_version.is_(None))
                            | (Scenario.generator_version.notin_(
                                LEGACY_GUARDRAIL_GENERATORS)))))


def rows_for_version(db: Session, version_id: str) -> tuple[list[dict], dict[str, list]]:
    """Latest completed run per scenario, plus its failures."""
    runs = (exclude_guardrail(db.query(TestRun))
              .filter(TestRun.agent_version_id == version_id,
                      TestRun.status == "complete")
              .order_by(TestRun.completed_at).all())
    latest: dict[str, TestRun] = {r.scenario_id: r for r in runs}
    scenarios = ({s.id: s for s in db.query(Scenario).filter(Scenario.id.in_(list(latest)))}
                 if latest else {})
    failures_by_run: dict[str, list] = {run.id: [] for run in latest.values()}
    if failures_by_run:
        for failure in db.query(FailureAnnotation).filter(
                FailureAnnotation.test_run_id.in_(list(failures_by_run))):
            failures_by_run[failure.test_run_id].append(failure)
    rows = [run_summary(run, scenarios.get(run.scenario_id), failures_by_run[run.id])
            for run in latest.values()]
    rows.sort(key=lambda r: (r["category"], r["scenario"]))
    return rows, failures_by_run


def compare_versions(older_version_id: str, newer_version_id: str, db: Session) -> dict:
    older = require(db, AgentVersion, older_version_id)
    newer = require(db, AgentVersion, newer_version_id)
    old_rows, _ = rows_for_version(db, older_version_id)
    new_rows, _ = rows_for_version(db, newer_version_id)
    return compare_report(older, newer, old_rows, new_rows)


def reanalyze_run(run_id: str, db: Session) -> dict:
    """Deterministic replay: re-grade a stored trace without re-running the agent.

    This is the half of "replay" that is actually reproducible. Re-executing a real
    LLM agent gives a different trace every time, so it cannot verify a detector
    change. Replaying the *recorded* trace through the current detectors can — and
    it costs no model calls, so an improved detector can be applied to the entire
    run history at once.
    """
    run = require(db, TestRun, run_id)
    scenario = db.get(Scenario, run.scenario_id)
    environment = db.get(MockEnvironment, scenario.mock_environment_id) if scenario else None
    version = db.get(AgentVersion, run.agent_version_id)
    agent = db.get(Agent, version.agent_id) if version else None

    traces = (db.query(ExecutionTrace).filter_by(test_run_id=run_id)
                .order_by(ExecutionTrace.step_number).all())
    if not traces:
        raise HTTPException(400, "Run has no stored trace to replay")

    previous = {"outcome": run.outcome, "score": run.reliability_score,
                "failures": sorted({f.failure_type for f in
                                    db.query(FailureAnnotation).filter_by(test_run_id=run_id)})}

    schemas = {t["name"]: t for t in (agent.profile or {}).get("tools", [])} if agent else {}
    # trusted_context is what tells the grounding check that the agent quoting its
    # own policy is quoting, not inventing. run_test passes it; this path did not,
    # so "deterministic replay" re-graded a correct citation as a hallucination and
    # moved the score — on a stored trace, with no model involved. The one thing a
    # replay must be is the same answer twice.
    #
    # The version's snapshot, not the agent's current prompt: re-grading an old
    # version against a prompt written after it is the same defect the guardrail
    # had.
    snapshot = (version.config_snapshot or {}) if version else {}
    trusted = snapshot.get("system_prompt_at_version")
    if trusted is None:
        trusted = (agent.system_prompt if agent else "") or ""
    schema = snapshot.get("tool_schema_at_version")
    if schema is None:
        schema = (agent.tool_schema if agent else {}) or {}
    schemas = {t["name"]: t for t in profile_agent(trusted, schema).to_dict().get("tools", [])}
    findings = detect_all(traces, environment.tool_definitions if environment else {},
                          scenario.expected_behavior if scenario else {},
                          scenario.initial_prompt if scenario else "",
                          run.final_state or {}, schemas,
                          trusted_context=trusted)
    annotations = classify(findings)

    for stale in db.query(FailureAnnotation).filter_by(test_run_id=run_id):
        db.delete(stale)
    for annotation in annotations:
        db.add(FailureAnnotation(test_run_id=run_id, detector_version=DETECTOR_VERSION,
                                 **annotation))
    outcome, score, breakdown = score_run(annotations, run.final_state or {},
                                          scenario.expected_behavior if scenario else {}, traces)
    run.outcome, run.reliability_score, run.metrics = outcome, score, breakdown
    # Re-grading moves the detector forward but not the oracle: the scenario was
    # written by whichever generator wrote it, and saying otherwise would let a
    # replay launder an old oracle as current.
    run.provenance = evaluator_stamp(scenario.generator_version if scenario else None)
    db.commit()

    current = {"outcome": outcome, "score": score,
               "failures": sorted({a["failure_type"] for a in annotations})}
    return {"run_id": run_id, "detector_version": DETECTOR_VERSION,
            "before": previous, "after": current,
            "changed": previous != current, "steps_replayed": len(traces)}
