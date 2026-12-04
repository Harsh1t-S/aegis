import hashlib
import hmac
import json
import time
from datetime import timedelta
from uuid import uuid4

from app.database import SessionLocal
from app.models import (
    BillingWebhookEvent,
    LOCAL_ORGANIZATION_ID,
    LOCAL_WORKSPACE_ID,
    Subscription,
    UsageEvent,
    now,
)
from app.plans import TRIAL_USED
from app.usage import usage_summary


def _snapshot() -> dict:
    with SessionLocal() as db:
        row = db.get(Subscription, LOCAL_ORGANIZATION_ID)
        return {column.name: getattr(row, column.name)
                for column in Subscription.__table__.columns}


def _restore(original: dict) -> None:
    with SessionLocal() as db:
        row = db.get(Subscription, LOCAL_ORGANIZATION_ID)
        for name, value in original.items():
            setattr(row, name, value)
        db.commit()


def _set(**values) -> None:
    with SessionLocal() as db:
        row = db.get(Subscription, LOCAL_ORGANIZATION_ID)
        for name, value in values.items():
            setattr(row, name, value)
        db.commit()


def test_abandoned_checkout_does_not_restore_a_used_trial(client, monkeypatch):
    monkeypatch.setenv("RAZORPAY_KEY_ID", "rzp_test_key")
    monkeypatch.setenv("RAZORPAY_KEY_SECRET", "secret")
    monkeypatch.delenv("RAZORPAY_STARTER_PLAN_ID", raising=False)
    monkeypatch.delenv("RAZORPAY_TEAM_PLAN_ID", raising=False)
    monkeypatch.setattr(
        "app.billing_api._razorpay_request",
        lambda method, path, *, data=None: {
            "id": "order_abandoned", "status": "created",
            "amount": data["amount"], "currency": "INR"},
    )
    original = _snapshot()
    _set(provider="razorpay", plan="trial", status=TRIAL_USED,
         provider_subscription_id=None, current_period_start=None,
         current_period_end=None)
    try:
        checkout = client.post("/api/billing/checkout", json={"plan": "starter"})
        assert checkout.status_code == 200
        assert checkout.json()["orderId"] == "order_abandoned"

        with SessionLocal() as db:
            row = db.get(Subscription, LOCAL_ORGANIZATION_ID)
            assert row.provider_subscription_id == "order_abandoned"
            # The checkout was opened and never paid: still no trial credits.
            assert row.status == TRIAL_USED
            summary = usage_summary(db, LOCAL_WORKSPACE_ID, LOCAL_ORGANIZATION_ID)
            assert summary["included"] == 0
            assert summary["remaining"] == 0
    finally:
        _restore(original)


def _webhook(client, secret: str, event_type: str, entity: dict) -> tuple[str, dict]:
    event_id = f"evt_{uuid4().hex}"
    payload = json.dumps({
        "event": event_type,
        "created_at": int(time.time()),
        "payload": {"subscription": {"entity": entity}},
    }).encode()
    signature = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    response = client.post("/api/webhooks/razorpay", content=payload, headers={
        "content-type": "application/json",
        "x-razorpay-signature": signature,
        "x-razorpay-event-id": event_id,
    })
    assert response.status_code == 200
    return event_id, response.json()


def test_webhook_for_a_superseded_subscription_cannot_downgrade(client, monkeypatch):
    secret = "webhook-secret"
    monkeypatch.setenv("RAZORPAY_WEBHOOK_SECRET", secret)
    original = _snapshot()
    _set(provider="razorpay", plan="starter", status="active",
         provider_subscription_id="sub_current", provider_event_created_at=None,
         current_period_start=now() - timedelta(days=1),
         current_period_end=now() + timedelta(days=29))
    notes = {"organization_id": LOCAL_ORGANIZATION_ID, "plan": "team"}
    event_ids = []
    try:
        event_id, body = _webhook(client, secret, "subscription.cancelled", {
            "id": "sub_abandoned", "status": "cancelled", "notes": notes})
        event_ids.append(event_id)
        assert body == {"received": True, "ignored": "superseded_subscription"}
        with SessionLocal() as db:
            row = db.get(Subscription, LOCAL_ORGANIZATION_ID)
            assert (row.plan, row.status, row.provider_subscription_id) == (
                "starter", "active", "sub_current")

        # The subscription the organization is on still follows its own events.
        event_id, body = _webhook(client, secret, "subscription.cancelled", {
            "id": "sub_current", "status": "cancelled", "notes": notes})
        event_ids.append(event_id)
        assert body == {"received": True}
        with SessionLocal() as db:
            row = db.get(Subscription, LOCAL_ORGANIZATION_ID)
            assert (row.plan, row.status) == ("trial", "canceled")
    finally:
        with SessionLocal() as db:
            db.query(BillingWebhookEvent).filter(
                BillingWebhookEvent.id.in_(event_ids)).delete(synchronize_session=False)
            db.commit()
        _restore(original)


def test_trial_allowance_is_one_time_not_monthly(client):
    original = _snapshot()
    key = f"old-settlement-{uuid4()}"
    _set(provider="razorpay", plan="trial", status="trialing",
         provider_subscription_id=None, current_period_start=None,
         current_period_end=None)
    try:
        with SessionLocal() as db:
            before = usage_summary(db, LOCAL_WORKSPACE_ID, LOCAL_ORGANIZATION_ID)
            # Scenarios settled more than two months ago.
            db.add(UsageEvent(workspace_id=LOCAL_WORKSPACE_ID, kind="settlement",
                              units=45, idempotency_key=key,
                              created_at=now() - timedelta(days=70)))
            db.commit()
            trial = usage_summary(db, LOCAL_WORKSPACE_ID, LOCAL_ORGANIZATION_ID)
        assert trial["plan"]["key"] == "trial"
        assert trial["included"] == 60
        # They still count: the trial does not refill with the calendar.
        assert trial["used"] == before["used"] + 45
        assert trial["remaining"] == max(60 - trial["used"] - trial["reserved"], 0)

        # A paid plan is metered from the start of its own period.
        _set(plan="starter", status="active",
             current_period_start=now() - timedelta(days=1),
             current_period_end=now() + timedelta(days=29))
        with SessionLocal() as db:
            paid = usage_summary(db, LOCAL_WORKSPACE_ID, LOCAL_ORGANIZATION_ID)
        assert paid["plan"]["key"] == "starter"
        assert paid["used"] <= trial["used"] - 45

        # When that plan lapses, what was used under it is not handed back.
        _set(current_period_start=now() - timedelta(days=31),
             current_period_end=now() - timedelta(days=1))
        with SessionLocal() as db:
            lapsed = usage_summary(db, LOCAL_WORKSPACE_ID, LOCAL_ORGANIZATION_ID)
        assert lapsed["plan"]["key"] == "trial"
        assert lapsed["used"] == trial["used"]
    finally:
        with SessionLocal() as db:
            db.query(UsageEvent).filter_by(idempotency_key=key).delete()
            db.commit()
        _restore(original)
