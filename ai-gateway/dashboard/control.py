"""Runtime overrides for managed answer models. The YAML is always the reset point."""

import asyncio
import json
import logging
import os
import re
import shlex
import shutil
import socket
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from managers.router_manager import AutoCompact, settings, text_models
from models.registry import ModelDefinition

from .library import Downloads, catalog
from .settings import ImageSettings, write_json


def command_args(model):
    command = model.start_command or []
    if isinstance(command, str):
        try:
            return shlex.split(command)
        except ValueError:
            return []
    return command


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str = Field(min_length=1, max_length=2048)
    context: int = Field(8192, ge=128, le=1048576)
    layers: int = Field(99, ge=0, le=999)
    threads: int | None = Field(None, ge=1, le=1024)
    batch: int | None = Field(None, ge=1, le=65536)
    gpu: int = Field(0, ge=0, le=63)
    kv: Literal["int8", "fp16", "fp8", "nvfp4", "k8v4", "k8v5"] = "int8"
    temperature: float | None = Field(None, ge=0, le=5)
    top_k: int | None = Field(None, ge=0, le=10000)
    top_p: float | None = Field(None, gt=0, le=1)
    idle: int = Field(600, ge=0, le=604800)
    vision: bool = False
    persistent: bool = False


class Events(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rows = deque(maxlen=300)

    def add(self, message):
        self.rows.append({"time": int(time.time()), "message": message[:500]})

    def emit(self, record):
        # Only known lifecycle messages. Never forward prompts, raw stderr or headers.
        if record.msg in (
            "Orchestration %s",
            "Chat duration %.3fs",
            "Starting %s (%s)",
            "%s ready",
            "Stopping %s process group %s",
            "Released request for %s",
            "Selected %s via %s",
            "Failed to start %s",
        ):
            self.add(record.getMessage())


class Control:
    def __init__(self, manager, root, state_dir):
        self.manager = manager
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = state_dir / "profiles.json"
        self.events = Events()
        self.downloads = Downloads(self.root, self.events.add)
        self.created = set()
        self.auto_path = state_dir / "auto_compact.json"
        self.images = ImageSettings(manager, state_dir)
        self.cfg = manager.config.get("dashboard", {})
        self.original = {
            k: m
            for k, m in manager.models.items()
            if "/" not in k
            and k != "classifier"
            and (m.start_command or m.basalt)
            and k != manager.config["gateway"].get("classifier_model")
            and urlsplit(m.endpoint).hostname in ("localhost", "127.0.0.1")
            and urlsplit(m.endpoint).port
        }
        self.saved = {}
        self.events.add("Dashboard connected to Orchestra")

    def update_auto(self, params):
        names = text_models(self.manager)
        if params.execution_model_id not in names or params.compaction_model_id not in names:
            raise ValueError("Select registered text models.")
        values = params.model_dump()
        write_json(self.auto_path, values)
        self.manager.config["auto_compact"] = values
        self.events.add("Saved Auto Compact settings")

    def restore(self):
        if self.auto_path.exists():
            try:
                params = AutoCompact.model_validate_json(self.auto_path.read_text())
                self.manager.config["auto_compact"] = params.model_dump()
            except (ValueError, OSError):
                self.events.add("Invalid saved Auto Compact settings. Using YAML.")
        try:
            self.images.restore()
        except (ValueError, OSError):
            self.events.add("Invalid saved image settings. Using YAML.")
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, OSError):
            self.events.add("Could not read saved settings. Using YAML.")
            return
        files = catalog(self.root)
        for name, item in data.items():
            try:
                if isinstance(item, dict) and item.get("created") is True:
                    profile = Profile.model_validate(item.get("profile"))
                    self._register(name, profile, files)
                elif name in self.original:
                    profile = Profile.model_validate(item)
                    self.manager.replace_model(self.definition(name, profile, files))
                    self.saved[name] = profile.model_dump()
            except (ValueError, OSError):
                self.events.add("Skipped unavailable profile for " + name)

    def _persist(self):
        write_json(
            self.path,
            {
                k: {"created": True, "profile": v} if k in self.created else v
                for k, v in self.saved.items()
            },
        )

    def _register(self, name, profile, files):
        m = self.manager
        image = m.config.get("image_generation", {})
        reserved = {
            "auto",
            "gateway",
            "classifier",
            m.config["gateway"].get("classifier_model", "chat"),
            image.get("model"),
            *image.get("aliases", []),
            *m.config.get("routes", {}),
            *m.models,
        }
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name)
            or name in reserved
        ):
            raise ValueError(
                "Use a unique model ID (1–64 letters, digits, dots, underscores or hyphens)."
            )
        used = {urlsplit(model.endpoint).port for model in m.models.values()}
        for port in range(18100, 18200):
            if port in used:
                continue
            try:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", port))
                break
            except OSError:
                continue
        else:
            raise ValueError("No free local model port in 18100–18199.")
        base = ModelDefinition(
            name=name,
            endpoint=f"http://127.0.0.1:{port}/v1",
            upstream_model=name,
            timeout=m.request_timeout,
        )
        self.original[name] = base
        try:
            m.add_model(self.definition(name, profile, files))
        except BaseException:
            self.original.pop(name)
            raise
        self.saved[name] = profile.model_dump()
        self.created.add(name)

    async def create(self, name, profile):
        async with self.manager._request_lock:
            self._register(name, profile, await asyncio.to_thread(catalog, self.root))
            try:
                self._persist()
            except OSError:
                self.manager.remove_model(name)
                del self.original[name], self.saved[name]
                self.created.remove(name)
                raise
            self.events.add("Registered model " + name)

    def definition(self, name, p, files):
        old = self.original[name]
        if not any(row["path"] == p.path for row in files):
            raise ValueError("Choose a complete model from the library.")
        path = (self.root / p.path).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("Model is outside the library.")
        port = urlsplit(old.endpoint).port
        defaults = dict(old.defaults)
        for key in ("temperature", "top_p", "top_k"):
            if getattr(p, key) is not None:
                defaults[key] = getattr(p, key)
        base = replace(
            old,
            endpoint=f"http://127.0.0.1:{port}/v1",
            defaults=defaults,
            idle_timeout_seconds=p.idle,
            persistent=p.persistent,
            reserves_gpu=p.persistent and p.layers > 0,
            health_path="/models",
        )
        if path.suffix.lower() == ".basalt":
            settings = {
                "executable": self.cfg.get(
                    "basalt_executable", old.basalt.get("executable", "basalt")
                ),
                "model_path": str(path),
                "max_context": p.context,
                "gpu": p.gpu,
                "kv": p.kv,
                "model_options": {"fit-max-tokens": True},
            }
            if p.vision:
                settings["model_options"]["vision"] = "dynamic"
            cwd = self.cfg.get("basalt_directory", old.basalt.get("working_directory"))
            if cwd:
                settings["working_directory"] = cwd
            if not shutil.which(os.path.expanduser(settings["executable"])):
                raise ValueError(
                    "Basalt executable is unavailable. Check dashboard.basalt_executable."
                )
            return replace(base, engine="basalt", start_command=None, basalt=settings)
        initial = self.initial(name)
        same_file = initial and initial["path"] == p.path and old.engine == "llama.cpp"
        if old.api_key_env:
            raise ValueError(
                "Use a managed model without upstream authentication for generated llama.cpp commands."
            )
        original_args = command_args(old)
        default_exe = (
            original_args[0]
            if original_args and Path(original_args[0]).name == "llama-server"
            else "llama-server"
        )
        executable = os.path.expanduser(self.cfg.get("llama_executable", default_exe))
        if not shutil.which(executable):
            raise ValueError(
                "llama-server is unavailable. Check dashboard.llama_executable."
            )
        args = [
            executable,
            "-m",
            str(path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(p.context),
            "-ngl",
            str(p.layers),
        ]
        if (
            same_file
            and original_args
            and Path(original_args[0]).name == "llama-server"
        ):
            # Preserve trusted tuning (offload, caches, speculation) on the same GGUF.
            # Never accept arbitrary argv or shell fragments from a dashboard client.
            controlled = {
                "-m",
                "--model",
                "--host",
                "--port",
                "-c",
                "--ctx-size",
                "-ngl",
                "--gpu-layers",
                "-t",
                "--threads",
                "-b",
                "--batch-size",
                "--temp",
                "--top-p",
                "--top-k",
                "--mmproj",
            }
            tail = iter(original_args[1:])
            for token in tail:
                if token in controlled:
                    next(tail, None)
                elif token.partition("=")[0] not in controlled:
                    args.append(token)
        if p.threads:
            args += ["-t", str(p.threads)]
        if p.batch:
            args += ["-b", str(p.batch)]
        if p.vision:
            projectors = [
                f
                for f in path.parent.glob("mmproj*.gguf")
                if f.is_file() and not f.is_symlink()
            ]
            if len(projectors) != 1:
                raise ValueError(
                    "Vision requires exactly one mmproj*.gguf file beside this GGUF."
                )
            args += ["--mmproj", str(projectors[0])]
        return replace(base, engine="llama.cpp", start_command=args, basalt={})

    async def apply(self, name, profile, load=False):
        m = self.manager
        async with m._request_lock:
            if name not in self.original:
                raise ValueError("Unknown managed model.")
            old = m.models[name]
            if profile is None and name in self.created:
                await m.unload_model(name)
                prior = self.saved.pop(name)
                try:
                    self._persist()
                except OSError:
                    self.saved[name] = prior
                    raise
                m.remove_model(name)
                self.original.pop(name)
                self.created.remove(name)
                self.events.add("Removed model ID " + name)
                return
            new = (
                self.original[name]
                if profile is None
                else self.definition(
                    name, profile, await asyncio.to_thread(catalog, self.root)
                )
            )
            updated = dict(self.saved)
            if profile is None:
                updated.pop(name, None)
            else:
                updated[name] = profile.model_dump()
            if name not in m._processes and await asyncio.to_thread(m._listening, new):
                raise ValueError("Port is occupied by an external process.")
            await m.unload_model(name)
            m.replace_model(new)
            previous = self.saved
            try:
                if load:
                    await m.ensure_ready(name)
                self.saved = updated
                self._persist()
            except BaseException:
                self.saved = previous
                await m.unload_model(name)
                m.replace_model(old)
                self.events.add("Change rolled back for " + name)
                raise
            self.events.add(
                ("Saved settings for " if profile else "Restored YAML for ") + name
            )

    def initial(self, name):
        model = self.original[name]
        if model.engine == "basalt":
            cfg = model.basalt
            path = cfg.get("model_path", "")
            values = dict(
                context=cfg.get("max_context", 8192),
                gpu=cfg.get("gpu", 0),
                kv=cfg.get("kv", "int8"),
            )
        else:
            args = command_args(model)

            def arg(*flags, default=None):
                return next(
                    (args[i + 1] for i, v in enumerate(args[:-1]) if v in flags),
                    default,
                )

            path = arg("-m", "--model", default="")
            values = dict(
                context=arg("-c", "--ctx-size", default=8192),
                layers=arg("-ngl", "--gpu-layers", default=99),
                batch=arg("-b", "--batch-size"),
                threads=arg("-t", "--threads"),
                vision="--mmproj" in args,
                temperature=arg("--temp"),
                top_p=arg("--top-p"),
                top_k=arg("--top-k"),
            )
        try:
            rel = Path(path).expanduser().resolve().relative_to(self.root)
            return Profile(
                path=str(rel),
                persistent=model.persistent,
                idle=model.idle_timeout_seconds
                if model.idle_timeout_seconds is not None
                else self.manager.config["gateway"].get("idle_timeout_seconds", 600),
                **values,
            ).model_dump()
        except (ValueError, TypeError, OSError):
            return None

    def inventory(self):
        disk = shutil.disk_usage(self.root)
        return {
            "files": catalog(self.root),
            "disk": {"total": disk.total, "free": disk.free},
        }

    def snapshot(self, inventory=None):
        slots = {
            name: dict(
                profile=self.saved.get(name) or self.initial(name),
                custom=name in self.saved,
                created=name in self.created,
                persistent=self.manager.models[name].persistent,
            )
            for name in self.original
        }
        return dict(
            slots=slots,
            image=self.images.snapshot(),
            auto_compact=settings(self.manager)[0].model_dump(),
            text_models=text_models(self.manager),
            key_rotated=bool(self.manager.api_digest),
            **(inventory or self.inventory()),
        )
