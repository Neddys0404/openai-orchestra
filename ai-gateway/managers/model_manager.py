from __future__ import annotations

import asyncio
import os
import signal
import tempfile
import socket
from urllib.parse import urlsplit
from models.backends import launch, probe
import subprocess
import time
import logging
from pathlib import Path
from typing import Any

import httpx
import yaml

from models.registry import ModelRegistry

logger = logging.getLogger(__name__)


class ModelManager:
    """Serializes GPU model switching and owns only processes it launches."""

    def __init__(self, config_path: str | Path | None = None):
        config_path = Path(config_path or Path(__file__).parents[1] / "config.yaml")
        self.config: dict[str, Any] = (
            yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        )
        gateway_config = self.config.setdefault("gateway", {})
        api_key_env = gateway_config.get("api_key_env")
        if api_key_env and not gateway_config.get("api_key"):
            gateway_config["api_key"] = os.getenv(api_key_env)
        self.request_timeout = float(gateway_config.get("request_timeout", 600))
        self.registry = ModelRegistry(
            self.config.get("models", {}), self.request_timeout
        )
        self.models = {name: self.registry.get(name) for name in self.registry.names()}
        self.active_model: str | None = None
        self.last_used: dict[str, float] = {}
        self._processes: dict[str, subprocess.Popen[Any]] = {}
        self.api_digest = None
        self.requests = 0
        self._switch = asyncio.Lock()
        self._runtime = {}
        self.states = {
            name: {"engine": m.engine, "state": "unknown"}
            for name, m in self.models.items()
        }
        # Request queue limit – configurable via gateway.max_concurrent_requests
        max_concurrent = int(
            self.config.get("gateway", {}).get("max_concurrent_requests", 10)
        )
        self._request_semaphore = asyncio.BoundedSemaphore(max_concurrent)
        self.started_at = time.monotonic()
        self._request_lock = asyncio.Lock()

    def add_model(self, model):
        self.registry.add(model)
        self.models[model.name] = model
        self.states[model.name] = {"engine": model.engine, "state": "unloaded"}

    def remove_model(self, name):
        if name in self._processes:
            raise RuntimeError("Cannot remove a running model")
        self.registry.remove(name)
        del self.models[name]
        del self.states[name]
        self.last_used.pop(name, None)
        if self.active_model == name:
            self.active_model = None

    def replace_model(self, model):
        """Caller holds admission or is initializing the gateway before serving."""
        if model.name in self._processes:
            raise RuntimeError("Cannot replace a model while it is running")
        self.registry.replace(model)
        self.models[model.name] = model
        self.states[model.name] = {"engine": model.engine, "state": "unloaded"}

    def validate_configuration(self) -> None:
        gateway_config = self.config.get("gateway", {})
        if gateway_config.get("require_api_key") and not (
            gateway_config.get("api_key") or self.api_digest
        ):
            env_name = gateway_config.get("api_key_env", "AI_GATEWAY_API_KEY")
            raise RuntimeError(
                f"Required gateway API key is missing. Set the {env_name} environment variable."
            )
        classifier_name = gateway_config.get("classifier_model")
        if classifier_name:
            self.registry.get(classifier_name)
        routes = self.config.get("routes", {})
        labels = gateway_config.get("classifier_labels")
        if labels is not None:
            if not isinstance(labels, list) or not all(
                isinstance(label, str) and label for label in labels
            ):
                raise RuntimeError(
                    "gateway.classifier_labels must be a list of non-empty strings."
                )
            if set(labels) != set(routes):
                raise RuntimeError(
                    "gateway.classifier_labels must match configured route names."
                )
        for route_name, route in routes.items():
            if not isinstance(route, dict) or not route.get("model"):
                raise RuntimeError(f"Route '{route_name}' must declare a model.")
            self.registry.get(route["model"])
        refiner = self.config.get("prompt_refiner", {})
        if not isinstance(refiner, dict):
            raise RuntimeError("prompt_refiner must be a mapping.")
        if refiner.get("enabled", False):
            refiner_model = refiner.get("model")
            if not isinstance(refiner_model, str) or not refiner_model:
                raise RuntimeError(
                    "prompt_refiner.model must be configured when refinement is enabled."
                )
            if isinstance(routes.get(refiner_model), dict):
                refiner_model = routes[refiner_model].get("model")
            self.registry.get(refiner_model)
            prompt_file = refiner.get("system_prompt_file")
            if not isinstance(prompt_file, str) or not prompt_file:
                raise RuntimeError(
                    "prompt_refiner.system_prompt_file must be configured when refinement is enabled."
                )
            prompt_path = Path(prompt_file).expanduser()
            if not prompt_path.is_absolute():
                prompt_path = Path(__file__).parents[1] / prompt_path
            if not prompt_path.is_file():
                raise RuntimeError(
                    f"Configured prompt refiner system prompt does not exist: {prompt_path}"
                )

    async def acquire_request(self) -> None:
        """Acquire the global request lock and record a new request.

        The original implementation only incremented ``self.requests`` when a
        model became ready.  That meant the counter reflected *model start
        events* rather than actual API calls, which is misleading for
        metrics consumers.  We now increment the counter on every call to
        ``acquire_request`` – i.e. whenever a client request is admitted.
        """
        await self._request_lock.acquire()
        # Increment per-request counter.
        self.requests += 1

    def release_request(self, model_name: str | None = None) -> None:
        if model_name in self.models:
            logger.info("Released request for %s", model_name)
        if model_name in self.last_used:
            self.last_used[model_name] = time.monotonic()
        if self._request_lock.locked():
            self._request_lock.release()

    async def get_endpoint(self, model_name: str) -> str:
        await self.ensure_ready(model_name)
        return self.registry.get(model_name).endpoint

    async def is_running(self, model_name: str) -> bool:
        model = self.registry.get(model_name)
        try:
            async with httpx.AsyncClient(timeout=2, headers=model.headers()) as client:
                state, progress = await probe(model, client)
        except (httpx.HTTPError, KeyError, ValueError, AttributeError, TypeError):
            state, progress = "unavailable", None
        self.states[model_name].update(state=state, percent=progress)
        return state == "ready"

    async def ensure_ready(self, model_name: str) -> None:
        async with self._switch:
            model = self.registry.get(model_name)
            for name in list(self._processes):
                if self._processes[name].poll() is not None:
                    await self.unload_model(name)
                elif (
                    name != model_name and self.models[name].endpoint == model.endpoint
                ):
                    if self.models[name].persistent:
                        raise RuntimeError("Endpoint reserved by persistent model")
                    await self.unload_model(name)
            if (
                model_name not in self.config.get("models", {})
                and model_name not in self._processes
            ):
                # A loopback port chosen for a new ID may have been claimed since registration.
                if await asyncio.to_thread(self._listening, model):
                    raise RuntimeError(f"Port for {model_name} is already in use")
                await self._start(model)
            elif not await self.is_running(model_name):
                await self._start(model)
            self.active_model = model_name
            self.last_used[model_name] = time.monotonic()

    @staticmethod
    def _listening(model):
        url = urlsplit(model.endpoint)
        try:
            with socket.create_connection((url.hostname, url.port or 80), timeout=0.3):
                return True
        except OSError:
            return False

    async def _start(self, model):
        name = model.name
        info = self.states[name]
        if not model.start_command and not (model.engine == "basalt" and model.basalt):
            raise RuntimeError(f"External model {name} is {info['state']}")
        await self.unload_model(name)
        started = time.monotonic()
        try:
            self._runtime[name] = tempfile.TemporaryDirectory(prefix="orchestra-")
            try:
                command, options = launch(model, Path(self._runtime[name].name))
            except (OSError, TypeError, AttributeError, KeyError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid {model.engine} settings or missing model/config file for {name}"
                ) from exc
            if model.engine == "basalt" and await asyncio.to_thread(
                self._listening, model
            ):
                raise RuntimeError(f"Basalt port occupied for {name}")
            classifier = self.config["gateway"].get("classifier_model")
            for other in list(self._processes):
                resident = self.models[other]
                if resident.persistent and (
                    resident.engine == "basalt" or resident.reserves_gpu
                ):
                    if name != classifier:
                        raise RuntimeError(
                            f"Persistent model {other} reserves the GPU. Unload it before switching."
                        )
                if not self.models[other].persistent:
                    await self.unload_model(other)
            if os.name == "nt":
                options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                options["start_new_session"] = True
            logger.info("Starting %s (%s)", name, model.engine)
            info.update(state="starting", percent=None)
            try:
                process = self._processes[name] = subprocess.Popen(command, **options)
            except (OSError, ValueError, TypeError) as exc:
                raise RuntimeError(
                    f"Cannot launch {name}. Check executable, working directory and environment."
                ) from exc

            async def wait_for_model():
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"{name} exited with code {process.returncode}. Check engine stderr."
                        )
                    if await self.is_running(name) and process.poll() is None:
                        info["startup_seconds"] = round(time.monotonic() - started, 2)
                        logger.info("%s ready", name)
                        return
                    if info["state"] in ("failed", "alias mismatch", "wrong server"):
                        raise RuntimeError(
                            f"{name} initialization error ({info['state']})"
                        )
                    await asyncio.sleep(1)

            await asyncio.wait_for(wait_for_model(), model.startup_timeout)
        except BaseException as exc:
            logger.warning("Failed to start %s", name)
            info["last_failure"] = (
                str(exc)
                if isinstance(exc, RuntimeError)
                else type(exc).__name__ + " during " + info["state"]
            )
            await self.unload_model(name)
            if isinstance(exc, asyncio.TimeoutError):
                raise RuntimeError(
                    f"{name} startup timed out after {model.startup_timeout}s"
                ) from exc
            raise

    async def shutdown(self) -> None:
        """Stop every process owned by this gateway during graceful shutdown."""
        async with self._request_lock:
            failures = []
            for name in list(self._processes):
                try:
                    await self.unload_model(name)
                except (RuntimeError, OSError, subprocess.TimeoutExpired):
                    logger.exception("Shutdown failed for %s", name)
                    failures.append(name)
            if failures:
                raise RuntimeError(f"Could not stop models {failures}")

    async def unload_if_idle(self) -> None:
        if self._request_lock.locked():
            return
        async with self._request_lock:
            timeout = float(
                self.config.get("gateway", {}).get("idle_timeout_seconds", 600)
            )
            now = time.monotonic()
            for model_name, last_used in list(self.last_used.items()):
                model = self.registry.get(model_name)
                limit = model.idle_timeout_seconds
                if not model.persistent and now - last_used > (
                    timeout if limit is None else limit
                ):
                    if model_name in self._processes:
                        try:
                            await self.unload_model(model_name)
                        except (RuntimeError, OSError, subprocess.TimeoutExpired):
                            logger.exception("Idle cleanup failed for %s", model_name)
                    else:
                        self.last_used.pop(model_name, None)
                        if self.active_model == model_name:
                            self.active_model = None

    async def release_models_for_image_generation(self) -> None:
        """Release every gateway-owned model once all active requests have drained.

        Image requests must have acquired ``_request_lock`` before calling this
        method.  That lock is held for the lifetime of a normal or streaming
        request, so reaching this point means no other session is using a
        managed model.  Persistent models are included deliberately: keeping a
        classifier warm is useful for chat routing, but it must not reserve
        VRAM while the image runtime needs the GPU.

        Only processes launched by this gateway are stopped.  A model server
        started outside the gateway is never in ``_processes`` and therefore
        cannot be safely released here.
        """
        if not self._request_lock.locked():
            raise RuntimeError(
                "Image generation must acquire the request lock before releasing models."
            )
        for model_name in list(self._processes):
            await self.unload_model(model_name)

    async def unload_model(self, model_name: str) -> bool:
        """Stop a gateway-owned process group, releasing the model's VRAM."""
        process = self._processes.get(model_name)
        if process:
            logger.info("Stopping %s process group %s", model_name, process.pid)
            stop = asyncio.create_task(
                asyncio.to_thread(self._stop, process, self.models[model_name])
            )
            try:
                await asyncio.shield(stop)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f"Could not stop {model_name}") from exc
            except asyncio.CancelledError:
                await stop
                raise
            finally:
                if not stop.cancelled() and stop.exception() is None:
                    self._forget(model_name)
        else:
            self._forget(model_name)
        return process is not None

    def _forget(self, name):
        self._processes.pop(name, None)
        runtime = self._runtime.pop(name, None)
        if runtime:
            runtime.cleanup()
        self.last_used.pop(name, None)
        if self.active_model == name:
            self.active_model = None
        self.states[name].update(state="unloaded", percent=None)

    @classmethod
    def _stop(cls, process, model):
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True
            )
        else:
            for sig, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
                try:
                    os.killpg(process.pid, sig)
                    until = time.monotonic() + seconds
                    while time.monotonic() < until:
                        process.poll()
                        os.killpg(process.pid, 0)
                        time.sleep(0.1)
                except ProcessLookupError:
                    break
            else:
                raise RuntimeError(f"Process group still present for {model.name}")
        process.wait(timeout=5)
        if model.engine == "basalt":
            for _ in range(50):
                if not cls._listening(model):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Basalt port still occupied")

    def health(self) -> dict[str, Any]:
        for name, process in self._processes.items():
            if process.poll() is not None:
                self.states[name].update(state="exited", percent=None)
        return {
            "models": {
                name: {
                    **state,
                    "managed": name in self._processes,
                    "persistent": self.models[name].persistent,
                    "pid": self._processes[name].pid
                    if name in self._processes
                    else None,
                    "idle_seconds": round(time.monotonic() - self.last_used[name], 1)
                    if name in self.last_used
                    else None,
                }
                for name, state in self.states.items()
            },
            "active_model": self.active_model,
            "managed_models": [
                name
                for name, process in self._processes.items()
                if process.poll() is None
            ],
            "request_in_progress": self._request_lock.locked(),
            "requests": self.requests,
            "uptime_seconds": round(time.monotonic() - self.started_at, 1),
        }


model_manager = ModelManager(os.getenv("ORCHESTRA_CONFIG"))
