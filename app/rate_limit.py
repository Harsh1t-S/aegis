"""Throttle the routes that cost the most to serve.

Counters live in the process, so on a serverless platform each warm instance
keeps its own. That bounds what one signed-in caller can make one instance do; it
is not a global quota. Anonymous routes are not covered here, because behind the
dashboard proxy every visitor arrives from the same address: limit those at the
platform edge.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque

WINDOW_SECONDS = 60.0

# (method, path pattern, requests per window per caller)
RULES: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("POST", re.compile(r"/api/agents/[^/]+/evaluate$"), 20),
    ("POST", re.compile(r"/api/evaluations/[^/]+/(guardrail|reanalyze)$"), 20),
    ("POST", re.compile(r"/api/test-runs/[^/]+/rerun$"), 20),
    ("POST", re.compile(r"/api/agents/[^/]+/suite-preview$"), 30),
    ("POST", re.compile(r"/api/(invitations|api-keys)$"), 10),
    ("POST", re.compile(r"/api/billing/(checkout|verify|portal)$"), 10),
)


def limit_for(method: str, path: str) -> tuple[str, int] | None:
    """The rule a request falls under, as (bucket name, limit)."""
    for rule_method, pattern, limit in RULES:
        if method == rule_method and pattern.search(path):
            return pattern.pattern, limit
    return None


class SlidingWindow:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str, limit: int,
                    window: float = WINDOW_SECONDS) -> float | None:
        """Record a request. Returns seconds to wait when it is over the limit."""
        current = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= current - window:
                hits.popleft()
            if len(hits) >= limit:
                return hits[0] + window - current
            hits.append(current)
            if len(self._hits) > 5000:
                for stale in [k for k, v in self._hits.items() if not v]:
                    del self._hits[stale]
            return None


_window = SlidingWindow()


def throttle(method: str, path: str, principal) -> float | None:
    """Seconds the caller must wait, or None when the request may proceed."""
    # The single-user local mode has one shared identity and no abuse to bound.
    if principal is None or principal.auth_type == "local":
        return None
    rule = limit_for(method.upper(), path)
    if rule is None:
        return None
    bucket, limit = rule
    caller = f"{principal.auth_type}:{principal.workspace_id or ''}:{principal.user_id}"
    return _window.retry_after(f"{caller}|{bucket}", limit)
