"""Operator maintenance commands for retention and expired reservations."""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import timedelta

from sqlalchemy import and_, func, or_

from .database import SessionLocal, set_session_context
from .models import (
    AgentVersion,
    BillingWebhookEvent,
    EvaluationJob,
    MockEnvironment,
    NotificationDelivery,
    Scenario,
    Subscription,
    TestRun,
    UsageReservation,
    Workspace,
    now,
)


logger = logging.getLogger("aegis.maintenance")


def operations_status() -> dict:
    """Return monitor-friendly queue, delivery and billing health signals."""
    db = SessionLocal()
    try:
        set_session_context(db, worker=True)
        current = now()
        queued = db.query(EvaluationJob).execution_options(
            include_all_workspaces=True).filter_by(status="queued")
        oldest = queued.with_entities(func.min(EvaluationJob.created_at)).scalar()
        oldest_seconds = int(max((current - oldest).total_seconds(), 0)) if oldest else 0
        alert_after = max(int(os.getenv("AEGIS_QUEUE_ALERT_SECONDS", "300")), 1)
        result = {
            "queuedJobs": queued.count(),
            "runningJobs": db.query(EvaluationJob).execution_options(
                include_all_workspaces=True).filter_by(status="running").count(),
            "expiredLeases": db.query(EvaluationJob).execution_options(
                include_all_workspaces=True).filter(
                EvaluationJob.status == "running",
                EvaluationJob.lease_until < current,
            ).count(),
            "oldestQueuedSeconds": oldest_seconds,
            "queueAlertSeconds": alert_after,
            "failedJobs": db.query(EvaluationJob).execution_options(
                include_all_workspaces=True).filter_by(status="failed").count(),
            "exhaustedNotifications": db.query(NotificationDelivery).execution_options(
                include_all_workspaces=True).filter(
                NotificationDelivery.status == "failed",
                NotificationDelivery.attempts >= 3,
            ).count(),
            "failedBillingWebhooks": db.query(BillingWebhookEvent).filter_by(
                status="failed").count(),
            "delinquentSubscriptions": db.query(Subscription).filter(
                Subscription.status.in_(["past_due", "unpaid"]),
            ).count(),
            "expiredReservations": db.query(UsageReservation).execution_options(
                include_all_workspaces=True).filter(
                UsageReservation.status == "reserved",
                UsageReservation.expires_at <= current,
            ).count(),
        }
        result["healthy"] = not any((
            result["expiredLeases"],
            result["failedJobs"],
            result["exhaustedNotifications"],
            result["failedBillingWebhooks"],
            result["oldestQueuedSeconds"] > alert_after,
        ))
        return result
    finally:
        db.close()


def retention(*, apply: bool = False) -> dict[str, int]:
    db = SessionLocal()
    counts = {"workspaces": 0, "evaluations": 0, "scenarios": 0, "reservations_expired": 0}
    try:
        set_session_context(db, worker=True)
        workspaces = db.query(Workspace).execution_options(
            include_all_workspaces=True).all()
        for workspace in workspaces:
            set_session_context(db, workspace_id=workspace.id)
            cutoff = now() - timedelta(days=max(workspace.retention_days, 1))
            versions = db.query(AgentVersion).filter(
                AgentVersion.workspace_id == workspace.id,
                AgentVersion.created_at < cutoff,
            ).all()
            if not versions:
                continue
            counts["workspaces"] += 1
            for version in versions:
                runs = db.query(TestRun).filter_by(
                    agent_version_id=version.id).all()
                scenario_ids = {run.scenario_id for run in runs}
                environment_ids = {
                    value for (value,) in db.query(Scenario.mock_environment_id)
                    .filter(Scenario.id.in_(scenario_ids)).all()
                } if scenario_ids else set()
                counts["evaluations"] += 1
                counts["scenarios"] += len(scenario_ids)
                if not apply:
                    continue
                db.delete(version)  # cascades runs, jobs, traces, findings and reviews
                db.flush()
                if scenario_ids:
                    db.query(Scenario).filter(
                        Scenario.id.in_(scenario_ids)).delete(synchronize_session=False)
                if environment_ids:
                    used = {
                        value for (value,) in db.query(Scenario.mock_environment_id)
                        .filter(Scenario.mock_environment_id.in_(environment_ids)).all()
                    }
                    removable = environment_ids - used
                    if removable:
                        db.query(MockEnvironment).filter(
                            MockEnvironment.id.in_(removable)).delete(
                                synchronize_session=False)
            if apply:
                db.commit()
        if not apply:
            db.rollback()
    finally:
        db.close()
    counts["reservations_expired"] = expire_reservations(apply=apply)
    return counts


def expire_reservations(*, apply: bool = False) -> int:
    """Release credits still held by reservations that outlived their window."""
    db = SessionLocal()
    try:
        set_session_context(db, worker=True)
        expired = db.query(UsageReservation).execution_options(
            include_all_workspaces=True).filter(
                UsageReservation.status == "reserved",
                UsageReservation.expires_at <= now(),
            ).all()
        if apply:
            for reservation in expired:
                reservation.refunded_units += max(
                    reservation.reserved_units
                    - reservation.settled_units
                    - reservation.refunded_units,
                    0,
                )
                reservation.status = "expired"
            db.commit()
        return len(expired)
    finally:
        db.close()


def retry_notifications(limit: int | None = None) -> dict[str, int]:
    """Send completion emails whose first attempt failed or was interrupted."""
    from .notifications import send_evaluation_notification

    db = SessionLocal()
    try:
        set_session_context(db, worker=True)
        query = db.query(NotificationDelivery).execution_options(
            include_all_workspaces=True).filter(
                NotificationDelivery.status.in_(["queued", "sending", "failed"]),
                NotificationDelivery.attempts < 3,
            )
        rows = query.limit(limit).all() if limit else query.all()
        targets = [(row.evaluation_id, row.workspace_id) for row in rows]
    finally:
        db.close()
    sent = sum(send_evaluation_notification(*target) for target in targets)
    return {"eligible": len(targets), "sent": sent}


def drain_stalled(deadline: float | None = None) -> dict[str, int]:
    """Advance evaluations that nobody is polling.

    A synchronous deployment executes scenarios inside the dashboard's progress
    poll. Close the tab and the evaluation stops with its credits reserved, so
    a scheduled call has to pick the work up.
    """
    from .engine import RUN_BUDGET_SECONDS, SYNC_RUNS, drain_pending

    result = {"evaluations": 0, "scenarios": 0}
    if not SYNC_RUNS:
        return result
    started = time.monotonic()
    db = SessionLocal()
    try:
        set_session_context(db, worker=True)
        stalled = (
            db.query(TestRun.agent_version_id, TestRun.workspace_id)
            .execution_options(include_all_workspaces=True)
            .outerjoin(EvaluationJob, EvaluationJob.test_run_id == TestRun.id)
            .filter(or_(
                TestRun.status == "pending",
                and_(EvaluationJob.status == "running",
                     EvaluationJob.lease_until < now()),
            ))
            .distinct().all()
        )
    finally:
        db.close()
    for version_id, workspace_id in stalled:
        budget = RUN_BUDGET_SECONDS - (time.monotonic() - started)
        if budget <= 0:
            break
        db = SessionLocal()
        try:
            set_session_context(db, worker=True, workspace_id=workspace_id)
            result["scenarios"] += drain_pending(db, version_id, budget, deadline)
            result["evaluations"] += 1
        finally:
            db.close()
    return result


def scheduled_maintenance(deadline: float | None = None) -> dict:
    """Everything a deployment without a resident worker needs done on a timer.

    Retention is left out on purpose: it deletes customer evidence, and stays a
    reviewed operator command.
    """
    result: dict = {}
    steps = {
        "drained": lambda: drain_stalled(deadline),
        "reservationsExpired": lambda: expire_reservations(apply=True),
        "notifications": lambda: retry_notifications(limit=5),
        "status": operations_status,
    }
    for name, step in steps.items():
        try:
            result[name] = step()
        except Exception as exc:  # noqa: BLE001 - one failed step must not hide the rest
            logger.exception("scheduled maintenance step %s failed", name)
            result[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Aegis data maintenance")
    parser.add_argument("command", choices=["retention", "notifications", "status"])
    parser.add_argument("--apply", action="store_true",
                        help="perform deletions; omission is a dry run")
    args = parser.parse_args()
    if args.command == "status":
        result = operations_status()
        print(json.dumps(result, sort_keys=True))
        if not result["healthy"]:
            raise SystemExit(1)
        return
    if args.command == "notifications":
        result = retry_notifications()
    else:
        result = retention(apply=args.apply)
    mode = ("retry" if args.command == "notifications" else
            "applied" if args.apply else "dry-run")
    print(f"{mode}: " + ", ".join(f"{key}={value}" for key, value in result.items()))


if __name__ == "__main__":
    main()
