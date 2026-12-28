"""Exclusive single-device coordinator. One scheduler per durable state directory."""

import asyncio
import hmac
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request, Response, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class Claim(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    required_mb: int = Field(gt=0, le=16384)
    ttl_seconds: int = Field(ge=120, le=120)


async def free_mb():
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await asyncio.wait_for(proc.communicate(), 2)
    if proc.returncode:
        raise RuntimeError("GPU telemetry unavailable")
    return int(out.strip())


class Coordinator:
    def __init__(self, manager, directory, token):
        import fcntl

        if (
            not token.isascii()
            or not token.isprintable()
            or len(token) < 32
            or " " in token
        ):
            raise RuntimeError("Invalid GPU coordinator secret")
        from dashboard.settings import fingerprint

        if (
            token == manager.config["gateway"].get("api_key")
            or fingerprint(token) == manager.api_digest
        ):
            raise RuntimeError("GPU secret must be separate")
        self.principal = fingerprint(token)
        self.manager = manager
        self.auth = b"Bearer " + token.encode()
        directory.mkdir(mode=0o700, exist_ok=True, parents=True)
        self.lock = (directory / "scheduler.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.db = sqlite3.connect(directory / "leases.db", timeout=0.2)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, mb INTEGER, until REAL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS owners(id TEXT PRIMARY KEY, principal TEXT)"
        )
        self.owner = None
        self.job = None
        self.task = None
        self.state = None
        self.deadline = 0
        self.unloaded = set()
        row = self.db.execute(
            "SELECT id,mb,until FROM jobs WHERE until>?", (time.time(),)
        ).fetchone()
        if row:
            self.job, self.mb, until = row
            owner = self.db.execute(
                "SELECT principal FROM owners WHERE id=?", (self.job,)
            ).fetchone()
            self.owner = owner[0] if owner else None
            self.state = "leased"
            self.deadline = time.monotonic() + until - time.time()

    def expire(self):
        if self.job and time.monotonic() >= self.deadline and not self.busy():
            self.db.execute("UPDATE jobs SET until=0 WHERE id=?", (self.job,))
            self.db.commit()
            self.job = self.state = None

    def busy(self):
        return self.task and not self.task.done()

    def gpu(self, name):
        model = self.manager.models[name]
        spec = self.manager.config.get("models", {}).get(name, {})
        return bool(
            model.basalt or model.start_command or model.reserves_gpu
        ) and not spec.get("cpu_only")

    async def guard(self, name):
        if not self.gpu(name):
            return
        self.expire()
        if self.job:
            raise HTTPException(
                503,
                "GPU reserved. Retry after the external job finishes.",
                headers={"Retry-After": "5"},
            )
        if not any(
            self.gpu(key) and key not in self.unloaded and proc.poll() is None
            for key, proc in self.manager._processes.items()
        ):
            try:
                ready = await free_mb() >= int(
                    os.getenv("ORCHESTRA_GPU_RELOAD_MB", "15000")
                )
            except Exception:
                ready = False
            if not ready:
                raise HTTPException(
                    503,
                    "GPU headroom unavailable. Retry later.",
                    headers={"Retry-After": "5"},
                )

    async def drain(self):
        # Never invoke process termination. Unsupported resident engines fail closed.
        m = self.manager
        async with m._request_lock, m._switch:
            for name, proc in list(m._processes.items()):
                if proc.poll() is not None or not self.gpu(name):
                    continue
                model = m.models[name]
                if model.engine != "basalt" or urlsplit(
                    model.endpoint
                ).hostname not in {"localhost", "127.0.0.1", "::1"}:
                    raise RuntimeError("Unsupported resident backend")
                async with httpx.AsyncClient(
                    headers=model.headers(), timeout=15, trust_env=False
                ) as client:

                    async def status():
                        res = await client.get(model.endpoint + "/status")
                        res.raise_for_status()
                        doc = res.json()
                        if doc["model"] != model.upstream_model or doc.get("loading"):
                            raise RuntimeError("Backend unavailable")
                        return doc["loaded"]

                    if await status() is True:
                        if proc.poll() is not None:
                            raise RuntimeError("Owned server exited")
                        res = await client.post(
                            model.endpoint + "/unload",
                            json={"model": model.upstream_model},
                        )
                        res.raise_for_status()
                    if await status() is not False:
                        raise RuntimeError("Backend still resident")
                self.unloaded.add(name)
                m.states[name]["state"] = "unloaded"
                m.last_used.pop(name, None)
                if m.active_model == name:
                    m.active_model = None

            for _ in range(10):
                if await free_mb() >= self.mb:
                    return
                await asyncio.sleep(0.2)
            raise RuntimeError("Insufficient VRAM")

    async def run(self):
        try:
            await asyncio.wait_for(self.drain(), 25)
            self.state = "ready"
        except Exception:
            self.state = "failed"

    async def claim(self, job, mb):
        # All transitions are synchronous on the one scheduler loop. Revalidate
        # after telemetry because a release or another retry can interleave.
        self.expire()
        if self.state == "ready" and self.job == job and self.mb == mb:
            task = self.task
            try:
                ready = await free_mb() >= mb
            except Exception:
                ready = False
            self.expire()
            if self.task is not task or self.job != job:
                return 409
            if self.state == "ready" and not ready:
                return 503
        return self.commit_claim(job, mb)

    def commit_claim(self, job, mb):
        self.expire()
        if self.job:
            if (
                self.job != job
                or self.owner != self.principal
                or self.mb != mb
                or self.busy()
            ):
                return 409
            if self.state == "failed":
                self.deadline = 0
                self.expire()
                return 503
            if self.state not in ("ready", "leased"):
                return 409
        else:
            if self.manager._request_lock.locked() or self.manager._switch.locked():
                return 409
            if self.db.execute("SELECT 1 FROM jobs WHERE id=?", (job,)).fetchone():
                return 409
            self.owner = self.principal
            self.job, self.mb, self.state = job, mb, "draining"
            self.deadline = time.monotonic() + 45
            self.task = asyncio.create_task(self.run())
            return 409
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO owners VALUES(?,?)", (job, self.principal)
            )
            self.db.execute(
                "INSERT OR REPLACE INTO jobs VALUES(?,?,?)",
                (job, mb, time.time() + 120),
            )
        self.deadline = time.monotonic() + 120
        self.state = "leased"
        return 204

    def release(self, job):
        self.expire()
        if self.job != job or self.owner != self.principal:
            return 404
        if self.state != "leased":
            # Abandon a pending claim without cancelling an in-flight backend operation.
            self.deadline = 0
            self.expire()
            return 404
        self.deadline = 0
        self.expire()
        return 204

    def close(self):
        self.db.close()
        self.lock.close()


def site(c):
    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False
    )

    @app.exception_handler(sqlite3.Error)
    async def unavailable(request, exc):
        return Response(status_code=503)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), c.auth
        ):
            return Response(status_code=401)
        return await call_next(request)

    @app.put("/v1/gpu/leases/{job_uuid}")
    async def put(job_uuid: UUID, body: Claim):
        return Response(status_code=await c.claim(str(job_uuid), body.required_mb))

    @app.delete("/v1/gpu/leases/{job_uuid}")
    async def delete(job_uuid: UUID):
        return Response(status_code=c.release(str(job_uuid)))

    return app


@asynccontextmanager
async def coordinator(manager):
    path = os.getenv("ORCHESTRA_GPU_TOKEN_FILE")
    if not path:
        yield
        return
    import uvicorn
    import socket
    from dashboard.server import AdminServer

    c = Coordinator(
        manager, Path(os.environ["ORCHESTRA_GPU_STATE"]), Path(path).read_text().strip()
    )
    manager.coordinator = c

    async def sweep():
        while True:
            await asyncio.sleep(1)
            try:
                c.expire()
            except sqlite3.Error:
                # Fail closed while the durable store is inaccessible.
                continue

    with socket.socket() as sock:
        sock.bind((os.getenv("ORCHESTRA_GPU_HOST", "127.0.0.1"), 8091))
        server = AdminServer(
            uvicorn.Config(site(c), lifespan="off", access_log=False, log_config=None)
        )
        runner = asyncio.create_task(server.serve(sockets=[sock]))
        timer = asyncio.create_task(sweep())
        try:
            yield
        finally:
            server.should_exit = True
            timer.cancel()
            await runner
            if c.busy():
                await c.task
            manager.coordinator = None
            c.close()
