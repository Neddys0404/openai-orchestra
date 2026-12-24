"""An optional admin-only HTTP listener on the gateway's event loop."""

import asyncio
import hmac
import logging
import os
import socket
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from managers.router_manager import AutoCompact

from .control import Control, Profile
from .settings import ImageParameters, fingerprint, rotate_key, state_directory


class Link(BaseModel):
    url: str = Field(max_length=4096)


class Rename(BaseModel):
    name: str


class ProfileName(BaseModel):
    display_name: str | None = Field(None, max_length=64)
    name: str = Field(min_length=1, max_length=64)


class DisplayName(BaseModel):
    display_name: str | None = Field(None, max_length=64)


class Change(BaseModel):
    profile: Profile
    load: bool = False


def create_site(control, key):
    site = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @site.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            header = request.headers.get("authorization", "")
            if not key or not hmac.compare_digest(
                header.encode(), ("Bearer " + key).encode()
            ):
                return JSONResponse(
                    {"detail": "Incorrect dashboard key."}, status_code=401
                )
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @site.get("/api/state")
    async def state():
        snapshot = control.snapshot(await asyncio.to_thread(control.inventory))
        return dict(
            **snapshot,
            health=control.manager.health(),
            events=list(control.events.rows),
            jobs=list(control.downloads.jobs.values())[::-1],
        )

    @site.put("/api/client-key")
    async def update_key(request: Request):
        # Validate manually so validation errors never echo a submitted secret.
        raw = await request.body()
        if len(raw) > 256 or not raw.isascii():
            raise HTTPException(400, "Invalid API key format.")
        rotate_key(control, raw.decode("ascii"), key)
        return {"ok": True}

    @site.put("/api/auto-compact")
    async def update_auto(request: Request, params: AutoCompact):
        profile = request.query_params.get("profile")
        async with control.manager._request_lock:
            control.update_auto(params, profile)
        return {"ok": True}

    @site.get("/api/profiles/{profile}")
    async def get_profile(profile: str):
        from managers.router_manager import profiles_config, profile_config

        if profile not in profiles_config(control.manager):
            raise HTTPException(404, "Unknown reasoning profile.")
        return profile_config(control.manager, profile).model_dump()

    @site.post("/api/profiles", status_code=201)
    async def create_profile(request: Request, body: ProfileName):
        await control.create_profile(body.name, display_name=body.display_name)
        return {"ok": True}

    @site.post("/api/profiles/{profile}/rename")
    async def rename_profile(profile: str, body: ProfileName):
        await control.rename_profile(profile, body.name, **body.model_dump(exclude={"name"}, exclude_unset=True))
        return {"ok": True}

    @site.delete("/api/profiles/{profile}")
    async def delete_profile(profile: str):
        await control.delete_profile(profile)
        return {"ok": True}

    @site.put("/api/profiles/{profile}/display-name")
    async def set_display_name(profile: str, body: DisplayName):
        await control.set_display_name(profile, body.display_name)
        return {"ok": True}

    @site.put("/api/images")
    async def update_images(params: ImageParameters):
        async with control.manager._request_lock:
            control.images.update(params)
            control.events.add("Saved image generation settings")
        return {"ok": True}

    @site.delete("/api/images")
    async def reset_images():
        async with control.manager._request_lock:
            control.images.update(None)
            control.events.add("Restored image generation settings")
        return {"ok": True}

    @site.post("/api/models/{name}", status_code=201)
    async def create(name: str, profile: Profile):
        await control.create(name, profile)
        return {"ok": True}

    @site.post("/api/downloads", status_code=202)
    async def download(link: Link):
        try:
            return control.downloads.queue(link.url)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except OSError as e:
            raise HTTPException(
                409,
                "Cannot write to models/downloads. Check the mount and permissions.",
            ) from e

    @site.post("/api/cancel")
    async def cancel(link: Link):
        task = control.downloads.tasks.get(link.url)
        if not task:
            raise HTTPException(404, "Job is no longer running.")
        task.cancel()
        return {"ok": True}

    @site.post("/api/models/{name}/rename")
    async def rename(name: str, change: Rename):
        await control.rename(name, change.name)
        return {"ok": True}

    @site.put("/api/models/{name}")
    async def update(name: str, change: Change):
        await control.apply(name, change.profile, change.load)
        return {"ok": True}

    @site.delete("/api/models/{name}/id")
    async def delete_id(name: str):
        await control.delete(name)
        return {"ok": True}

    @site.delete("/api/models/{name}")
    async def reset(name: str):
        await control.apply(name, None)
        return {"ok": True}

    @site.post("/api/models/{name}/stop")
    async def stop(name: str):
        async with control.manager._request_lock:
            if name not in control.original or not await control.manager.unload_model(
                name
            ):
                raise HTTPException(409, "No managed server to unload.")
        return {"ok": True}

    @site.exception_handler(ValueError)
    @site.exception_handler(RuntimeError)
    @site.exception_handler(OSError)
    async def failure(request, error):
        message = (
            "Check file access and free disk space."
            if isinstance(error, OSError)
            else str(error)
        )
        return JSONResponse({"detail": message}, status_code=409)

    site.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
    return site


class AdminServer(uvicorn.Server):
    def capture_signals(self):
        # The main Uvicorn server owns process signals.
        return nullcontext()


@asynccontextmanager
async def dashboard(manager):
    key = os.getenv("ORCHESTRA_DASHBOARD_KEY")
    if path := os.getenv("ORCHESTRA_DASHBOARD_KEY_FILE"):
        key = Path(path).read_text().strip()
    if not key:
        yield
        return
    if (
        len(key) < 16
        or key == manager.config["gateway"].get("api_key")
        or fingerprint(key) == manager.api_digest
    ):
        raise RuntimeError("Use a separate dashboard key of at least 16 characters.")
    root = Path(
        os.getenv(
            "ORCHESTRA_MODELS_DIR", Path(__file__).resolve().parents[2] / "models"
        )
    )
    control = Control(manager, root, state_directory())
    control.restore()
    loggers = {
        logging.getLogger(name): logging.getLogger(name).level
        for name in ("managers.model_manager", "api.openai")
    }
    for logger in loggers:
        logger.setLevel(logging.INFO)
        logger.addHandler(control.events)
    try:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(
                (
                    os.getenv("ORCHESTRA_DASHBOARD_HOST", "127.0.0.1"),
                    int(os.getenv("ORCHESTRA_DASHBOARD_PORT", "8080")),
                )
            )
            server = AdminServer(
                uvicorn.Config(
                    create_site(control, key),
                    lifespan="off",
                    access_log=False,
                    log_config=None,
                    timeout_graceful_shutdown=10,
                )
            )
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Dashboard failed to start")
                    await asyncio.sleep(0.02)
                yield
            finally:
                server.should_exit = True
                await task
    finally:
        for logger, level in loggers.items():
            logger.removeHandler(control.events)
            logger.setLevel(level)
        await control.downloads.close()
