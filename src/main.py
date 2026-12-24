"""
FoodChat API entry point.

Startup: create/migrate the database schema, then initialize the service
singletons (chat → weekly → orchestrator; see services/__init__.py).

External dependencies (all via env, see .env.example):
  - Groq API           — every LLM call (agents.py, backend/groq.py)
  - RecipeWrangler     — recipe candidates (services/candidates_client.py)
  - WiseFood API       — member profiles (backend/platform.py)
  - DATABASE_URL       — session store (SQLite file by default; PostgreSQL in M5)

No data files, vector stores, or embedding models are required to boot.
"""

import logging

import obs_context
import wf_telemetry
import os
import threading
from contextlib import asynccontextmanager

from dotenv import load_dotenv

# Load .env before any module reads os.getenv at import time (agents, backends).
load_dotenv()

from fastapi import FastAPI  # noqa: E402 — must follow load_dotenv()

import auth  # noqa: E402
import forwarded_identity  # noqa: E402
import reply_language  # noqa: E402
from db import init_db  # noqa: E402
from routers import foodchat_router, review_router  # noqa: E402
from services import (  # noqa: E402
    init_chat_service,
    init_weekly_plan_service,
    init_memory_service,
    init_orchestrator_service,
)

# Both Dockerfile stages set LOG_LEVEL (DEBUG in dev, INFO in prod) and nothing
# read it, so the dev image logged at INFO exactly like production. Validated
# against a fixed set rather than getattr(logging, ...): an unknown value falls
# back to INFO, because a typo'd log level must not stop the pod from booting.
_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()
# `force=True` because basicConfig is a no-op once the root logger has
# handlers — which it does under pytest and under uvicorn's own log config, so
# without this the level and format silently did not apply there.
logging.basicConfig(
    level=_LOG_LEVEL if _LOG_LEVEL in _LOG_LEVELS else "INFO",
    format="%(asctime)s [%(levelname)s] %(name)s: [%(request_id)s] %(message)s",
    force=True,
)
# Every line carries the correlation id of the request that caused it — the same
# id the gateway assigned and forwarded — so one user action can be followed
# across services. LOG_FORMAT=json additionally preserves `extra={...}` fields,
# which the text formatter silently drops.
_LOG_JSON = (os.getenv("LOG_FORMAT", "text") or "text").strip().lower() == "json"
for _handler in logging.getLogger().handlers:
    _handler.setFormatter(
        obs_context.JsonFormatter()
        if _LOG_JSON
        else obs_context.ContextTextFormatter(
            "%(asctime)s [%(levelname)s] %(name)s: [%(request_id)s] %(message)s"
        )
    )
obs_context.install_log_filter()
# Report turns and model spend back to the gateway, which owns the
# analytics store. No-op unless ANALYTICS_ENABLED and an ingest secret
# are both set.
wf_telemetry.TELEMETRY.start(app="foodchat")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown for Langfuse (entirely optional — no-op without keys).

    Startup seeds the prompt registry into Langfuse in a DAEMON thread so a
    slow or down Langfuse never delays or fails pod boot. Seeding is idempotent
    (creates only missing prompts; never overwrites UI edits). Shutdown flushes
    buffered traces so the last requests aren't lost on pod termination.
    """
    def _seed_prompts() -> None:
        try:
            from prompts import sync_prompts
            result = sync_prompts()
            # Always logged, and the created NAMES with it. A deploy that adds
            # prompts needs one line saying which ones landed — the counts
            # alone cannot tell you whether the twelve you expected are the
            # twelve that arrived, and the alternative is opening the UI and
            # comparing by eye.
            if result.get("names"):
                logger.info(
                    "Langfuse prompt sync created %d: %s",
                    result["created"], ", ".join(result["names"]),
                )
            if result.get("unchecked") or result.get("failed"):
                logger.warning(
                    "Langfuse prompt sync incomplete: %s — rerun happens on "
                    "the next boot", result,
                )
            elif any(v for k, v in result.items() if k != "names"):
                logger.info("Langfuse prompt sync: %s", result)
        except Exception as exc:  # observability must never break the app
            logger.warning("Langfuse prompt sync failed: %s", exc)
        # Then fetch the live text once, here in the background, so turns
        # compile with it from the start without ever waiting on Langfuse.
        try:
            from prompts import warm_prompts
            warm_prompts()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse prompt warm-up failed: %s", exc)

    threading.Thread(
        target=_seed_prompts, name="langfuse-prompt-sync", daemon=True
    ).start()

    # Chat retention (FOODCHAT_RETENTION_DAYS; off by default). A daemon
    # thread: deleting old conversations must never delay or fail a boot.
    try:
        import retention

        retention.start_sweeper()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chat retention not started: %s", exc)

    # Optional: size anyio's worker pool, which every sync handler shares
    # (40 by default). Turn admission (services.admission) already keeps the
    # long-running turns to a fraction of it; raise this together with
    # FOODCHAT_MAX_CONCURRENT_TURNS if a bigger pod should run more at once.
    pool_size = (os.getenv("FOODCHAT_THREADPOOL_SIZE") or "").strip()
    if pool_size:
        try:
            import anyio.to_thread

            anyio.to_thread.current_default_thread_limiter().total_tokens = max(1, int(pool_size))
            logger.info("Worker thread pool sized to %s", pool_size)
        except Exception as exc:  # a bad value must not stop the pod
            logger.warning("Ignoring FOODCHAT_THREADPOOL_SIZE=%r: %s", pool_size, exc)

    yield

    from backend.observability import flush_langfuse
    flush_langfuse()


app = FastAPI(
    title="FoodChat API",
    description="Session-based meal planning chat API",
    version="2.0.0",
    lifespan=lifespan,
)

logger.info("Initializing database...")
init_db()
logger.info("Database initialized.")

# Order matters: the orchestrator requires chat + weekly + memory services.
init_chat_service()
init_weekly_plan_service()
init_memory_service()
init_orchestrator_service()
logger.info("Services initialized (chat, weekly, memory, orchestrator).")

# Verify the gateway's signed member assertion on every member-scoped request.
# Registered before the router so a route cannot be reached without it — see
# auth.py for why the gateway is the only party that can make this assertion.
app.middleware("http")(auth.assertion_middleware)

# Adopt the gateway's X-Request-Id (or mint one for a direct caller). Added
# after the assertion middleware, so it sits outermost: the id exists before
# anything else can log, including an assertion rejection.
app.add_middleware(obs_context.RequestContextMiddleware)

# The reader's interface language (the gateway forwards X-Locale), for every
# text written for them. Outermost, so the assertion middleware's child task
# inherits it.
app.add_middleware(reply_language.ReplyLanguageMiddleware)

# The gateway's FoodScholar-audience identity assertion, relayed verbatim on
# FoodScholar calls made for THIS request only (never cached or logged).
# Outermost for the same reason as the language.
app.add_middleware(forwarded_identity.ForwardedIdentityMiddleware)

if auth.mode() == "enforced":
    logger.info("Member assertions ENFORCED (FOODCHAT_ASSERTION_SECRET is set).")
elif auth.mode() == "unsigned":
    logger.warning(
        "FOODCHAT_ALLOW_UNSIGNED is on and FOODCHAT_ASSERTION_SECRET is not set: "
        "FoodChat will accept any member_id it is given. Local development "
        "only: anything that can reach this port can act as any member."
    )
else:
    # Fail closed. This line used to be a warning followed by serving every
    # request unverified, which is how production ran without the secret.
    logger.error(
        "FOODCHAT_ASSERTION_SECRET is not set: every member-scoped request will "
        "be REFUSED (503) and /foodchat/ready reports not ready. Set the same "
        "secret here and on the gateway, or FOODCHAT_ALLOW_UNSIGNED=1 for local "
        "development only."
    )

app.include_router(foodchat_router.router)
# Review-scoped reads, gated at the gateway on an admin or expert token. Kept
# out of the member-scoped router so its ownership guarantee stays absolute.
app.include_router(review_router.router)


@app.get("/")
def root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to FoodChat API",
        "docs": "/docs",
        "health": "/foodchat/health",
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("SERVER_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
