import math
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import is_hosted
from .access import access_state
from .auth import auth_disabled, authenticate_request, require_api_key_scope
from .billing_api import router as billing_router
from .classifier import TAXONOMY
from .cron_api import router as cron_router
from .database import initialize_database
from .frontend_api import public_router as public_report_router
from .frontend_api import router as frontend_router
from .legacy_api import router as legacy_router
from .rate_limit import throttle
from .saas_api import router as saas_router
from .scenarios import GENERATOR_VERSION


DB_READY = {"ok": False, "error": None, "migrated": []}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create tables if we can, but never let a bad database kill the process.

    On a read-only serverless filesystem the default SQLite URL cannot even be
    created, and raising here turns every route — including /health — into an
    opaque 500. Recording the failure instead means the deployment comes up and
    can say precisely what is wrong.
    """
    try:
        DB_READY["migrated"] = initialize_database()
        DB_READY["ok"] = True
    except Exception as exc:  # noqa: BLE001 - surfaced through /health
        DB_READY["error"] = f"{type(exc).__name__}: {exc}"[:400]
    yield


app = FastAPI(title="Aegis — Agent Evaluation & Reliability API", version="1.0.0",
              lifespan=lifespan)


def _secure_response(response, *, path: str):
    """Apply the same browser protections to successful and early responses."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=(), payment=()")
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"

    if is_hosted():
        response.headers["Strict-Transport-Security"] = (
            "max-age=63072000; includeSubDomains; preload")
    return response


@app.middleware("http")
async def protect_mutations(request: Request, call_next):
    # Customer data is private for every method. Only health/docs, curated public
    # configuration, and the signature-verified billing webhook are anonymous.
    path = request.url.path
    public = path.startswith("/api/shared-reports/") or path in {
        "/", "/health", "/taxonomy", "/docs", "/docs/oauth2-redirect",
        "/redoc", "/openapi.json", "/api/public/config", "/api/webhooks/razorpay",
        # Authenticated by CRON_SECRET inside the handler.
        "/api/cron/maintenance",
    }
    if request.method != "OPTIONS" and path.startswith("/api/") and not public:
        try:
            # Verification reads the database or calls the identity provider.
            # Doing that on the event loop stalled every other request.
            request.state.principal = await run_in_threadpool(
                authenticate_request, request)
            require_api_key_scope(request, request.state.principal)
        except HTTPException as exc:
            return _secure_response(JSONResponse(
                {"detail": exc.detail},
                status_code=exc.status_code,
                headers={"Cache-Control": "no-store"},
            ), path=path)
        wait = throttle(request.method, path, request.state.principal)
        if wait is not None:
            return _secure_response(JSONResponse(
                {"detail": "Too many requests. Wait a moment and try again."},
                status_code=429,
                headers={"Retry-After": str(max(1, math.ceil(wait))),
                         "Cache-Control": "no-store"},
            ), path=path)
    elif request.method != "OPTIONS" and not public:
        # The old snake_case API is retained for administrators and CI migration,
        # but browser users never receive access to its unscoped record shapes.
        # It has no workspace ownership model, so it must never exist on a hosted
        # multi-tenant deployment even when an obsolete shared key is present.
        if is_hosted():
            return _secure_response(JSONResponse(
                {"detail": "Not found."}, status_code=404,
                headers={"Cache-Control": "no-store"},
            ), path=path)
        access = access_state(request)
        if not access["authorized"]:
            return _secure_response(JSONResponse(
                {"detail": "Administrative API access required."},
                status_code=401 if access["configured"] else 404,
                headers={"Cache-Control": "no-store"},
            ), path=path)
    response = await call_next(request)
    return _secure_response(response, path=path)

# In production the dashboard reaches the API through a same-origin /api rewrite,
# so CORS only matters for local development and preview deploys. Only this
# product's own deployments qualify: any other site on the shared hosting
# domain is someone else's code.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin for origin in [os.getenv("APP_URL", "").rstrip("/")]
                   if origin],
    allow_origin_regex=(r"https?://(localhost|127\.0\.0\.1)(:\d+)?"
                        r"|https://(agent-aegis|aegis-dashboard)[\w-]*\.vercel\.app"),
    # PATCH is how the console edits an agent between versions; leaving it out
    # made "save changes" fail from any cross-origin caller.
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# health & metadata
# --------------------------------------------------------------------------- #
app.include_router(saas_router)
app.include_router(billing_router)
app.include_router(cron_router)
app.include_router(public_report_router)
app.include_router(frontend_router)
if not is_hosted():
    # No workspace ownership model: local tooling only, never mounted when hosted.
    app.include_router(legacy_router)

@app.get("/", include_in_schema=False)
def root():
    """The dashboard is the only UI; it proxies /api to this service on one origin."""
    return {"service": "Aegis evaluator API", "docs": "/docs",
            "dashboard": "served by the frontend, which proxies /api here"}


@app.get("/health")
def health():
    import os

    from .provenance import evaluator_stamp

    # No credential is baked into the source any more, so "it started up" is not
    # the same as "it is storing anything". An ephemeral SQLite file on a
    # serverless filesystem accepts every write and loses it between invocations,
    # which looks healthy and is not — say so by name.
    ephemeral = (os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))         and not os.getenv("DATABASE_URL")
    from . import CONFIG_SOURCE

    body = {"evaluator": evaluator_stamp(), "generator": GENERATOR_VERSION,
            "migrated": DB_READY.get("migrated") or [],
            "auth": {"required": not auth_disabled()},
            "execution": {"mode": "durable-worker" if os.getenv(
                "AEGIS_DURABLE_QUEUE", "1" if os.getenv("VERCEL") else "0") == "1"
                else "in-process"},
            # Names and provenance only, never values. Answers "can the committed
            # fallback file be deleted without taking production down?" without
            # anyone having to redeploy to find out.
            "configSource": CONFIG_SOURCE}
    from .adapters import LLMAgentAdapter

    configured = LLMAgentAdapter()._configured_order({})
    body["llm"] = {"models": LLMAgentAdapter.default_pool(), "configured": bool(configured)}
    if ephemeral:
        return JSONResponse({
            **body, "status": "degraded", "database": "ephemeral",
            "detail": "DATABASE_URL is not set, so this instance is writing to a "
                      "temporary SQLite file that does not survive the invocation.",
            "fix": "Set DATABASE_URL in the Vercel project's environment variables.",
        }, status_code=503)
    if DB_READY["ok"]:
        return {**body, "status": "ok", "database": "connected"}
    return JSONResponse({
        **body,
        "status": "degraded",
        "database": "unavailable",
        "detail": DB_READY["error"],
        "fix": "Set DATABASE_URL in the deployment environment, then redeploy.",
    }, status_code=503)


@app.get("/taxonomy")
def taxonomy():
    """The six failure classes — the single source of truth for the UI's charts."""
    return {"failure_types": [{"key": key, **value} for key, value in TAXONOMY.items()]}
