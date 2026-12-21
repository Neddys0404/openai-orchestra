from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from dashboard.server import dashboard
from dashboard.settings import restore_key, state_directory
from api.health import router as health_router
from api.images import image_generator, router as images_router, _cleanup_task
from api.openai import router as openai_router
from api.tools import router as tools_router
from managers.model_manager import model_manager


async def _idle_monitor() -> None:
    while True:
        await asyncio.sleep(5)
        await model_manager.unload_if_idle()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Validate configuration before the app starts handling requests.
    restore_key(model_manager, state_directory())
    model_manager.validate_configuration()
    try:
        image_generator.validate_configuration()
    except (ValueError, RuntimeError, OSError, TypeError):
        logging.getLogger(__name__).warning("Image backend unavailable. Check image_generation settings.")
    task_idle = asyncio.create_task(_idle_monitor())
    task_cleanup = asyncio.create_task(_cleanup_task())
    try:
        async with dashboard(model_manager):
            yield
    finally:
        task_idle.cancel()
        task_cleanup.cancel()
        # Await cancellation of both background tasks
        with suppress(asyncio.CancelledError):
            await task_idle
            await task_cleanup
        await model_manager.shutdown()


app = FastAPI(title="AI Gateway", version="1.0.0", lifespan=lifespan)

# ---------------------------------------------------------------------
# Global OpenAI‑style error handler
# ---------------------------------------------------------------------
@app.exception_handler(HTTPException)
async def openai_http_exception_handler(request: Request, exc: HTTPException):
    """Return errors in the OpenAI compatible envelope.

    The gateway previously returned FastAPI's default ``{"detail": ...}``.
    Clients that expect the OpenAI error schema look for an ``error`` object
    containing ``message`` and ``type``.  This handler preserves the original
    status code while wrapping the detail in that structure.
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": exc.detail, "type": "invalid_request_error"}},
    )

# ---------------------------------------------------------------------
# Request size limit middleware
# ---------------------------------------------------------------------
def chat_body_limit(config: dict) -> int:
    mib = config.get("gateway", {}).get("max_chat_body_mib", 64)
    if type(mib) is not int or mib < 1:
        raise ValueError("gateway.max_chat_body_mib must be a positive integer")
    return mib * 1024 * 1024


MAX_CHAT_BODY = chat_body_limit(model_manager.config)
MAX_BODY_SIZE = 10 * 1024 * 1024


class RequestSizeLimit:
    """Reject large declared bodies early and count streamed bytes without buffering."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request = Request(scope)
        path = scope["path"].removeprefix(scope.get("root_path", ""))
        limit = MAX_CHAT_BODY if path == "/v1/chat/completions" else MAX_BODY_SIZE
        detail = f"Request body too large. Maximum allowed is {limit} bytes."
        try:
            declared = int(request.headers.get("content-length", "0"))
            if declared < 0:
                raise ValueError
        except ValueError:
            error = HTTPException(400, "Invalid Content-Length.")
        else:
            error = HTTPException(413, detail) if declared > limit else None
        if error:
            # Middleware is outside the route exception handler.
            response = await openai_http_exception_handler(request, error)
            return await response(scope, receive, send)

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # This runs inside the route while it reads the request.
                    raise HTTPException(413, detail)
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(RequestSizeLimit)
app.include_router(openai_router, prefix="/v1", tags=["OpenAI-compatible API"])
app.include_router(images_router, prefix="/v1/images", tags=["OpenAI-compatible image API"])
app.include_router(health_router, prefix="/health", tags=["Operations"])
app.include_router(tools_router, prefix="/tool", tags=["Local tools"])


@app.get("/")
async def root():
    return {"status": "AI Gateway is running", "docs": "/docs"}
