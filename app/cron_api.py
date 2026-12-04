"""Scheduled entry point for deployments that have no resident worker."""
from __future__ import annotations

import hmac
import os
import time

from fastapi import APIRouter, HTTPException, Request

from .engine import REQUEST_DEADLINE_SECONDS
from .maintenance import scheduled_maintenance

router = APIRouter(prefix="/api", tags=["maintenance"])


@router.get("/cron/maintenance")
def run_scheduled_maintenance(request: Request):
    """Called by the platform scheduler with `Authorization: Bearer $CRON_SECRET`.

    The route sits outside session authentication, so it refuses every caller
    until the secret is configured.
    """
    started = time.monotonic()
    secret = os.getenv("CRON_SECRET", "")
    if not secret:
        raise HTTPException(503, "CRON_SECRET is not configured")
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
            supplied.encode(), secret.encode()):
        raise HTTPException(401, "Unauthorized")
    deadline = started + REQUEST_DEADLINE_SECONDS if REQUEST_DEADLINE_SECONDS else None
    return scheduled_maintenance(deadline)
