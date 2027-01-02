"""Dashboard management of local model definitions and launch settings."""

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
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from managers.router_manager import (
    AUTO,
    LEGACY,
    MAX_REASONING_LAYERS,
    AutoCompact,
    display_names,
    profile_config,
    profiles_config,
    settings,
    text_models,
)
from models.backends import FORK, FORK_ROOT, pack_info
from models.registry import ModelDefinition, ModelRegistry

from .config import document, save
from .library import Downloads, catalog

PROFILE_MODEL_FIELDS = ("compaction_model_id", "execution_model_id", "milestone_model_id", "verifier_model_id")
PROFILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,63}")


def singular_model_ids(manager):
    routes = manager.config.get("routes")
    if not isinstance(routes, dict):
        # The live config may not carry routes; the document always does.
        routes = document(manager).get("routes")
    return {
        "auto",
        "gateway",
        *manager.registry.names(),
        *(routes if isinstance(routes, dict) else {}),
    }


def validate_profile_name(name, manager, current=None):
    """Auto-mode names are client-facing. Keep them distinct from models and routes."""
    if not isinstance(name, str) or not PROFILE_NAME.fullmatch(name):
        raise ValueError(
            "Use 1-64 letters, digits, spaces, dots, underscores or hyphens."
        )
    if name.strip() != name or name.strip() in AUTO:
        raise ValueError("The profile name cannot be empty or a reserved auto alias.")
    if name in ("auto", "gateway") and current != name:
        raise ValueError("auto and gateway are reserved built-in profiles.")
    # A singular model ID owns this name: clients would bypass the pipeline.
    if name in singular_model_ids(manager) and current != name:
        raise ValueError(
            '"' + name + '" is already a singular model ID. '
            "Mode names must differ from every model ID and route name."
        )
    reserved = {
        *AutoCompact.model_fields,
        *text_models(manager),
        *profiles_config(manager),
    }
    if name in reserved and current != name:
        raise ValueError(
            "The profile name must differ from every model ID and route name."
        )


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
    variant: Literal["basalt", "basalt-abliter8"] = "basalt"
    spec: int | None = Field(None, ge=0, le=32)
    min_p: float | None = Field(None, ge=0, le=1)
    vram_reserve_mib: int | None = Field(None, ge=0, le=1048576)
    ram_reserve_mib: int | None = Field(None, ge=512, le=1048576)
    resident_budget_gib: int | None = Field(None, ge=1, le=1024)
    expert_cache: int | None = Field(None, ge=0, le=100000)
    prompt_cache: int | None = Field(None, ge=0, le=64)
    reasoning_effort: Literal["none","low","medium","high","xhigh","max"] | None = None
    ablate: str | None = Field(None, max_length=1024)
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


FORK_OPTIONS = ("spec", "vram_reserve_mib", "ram_reserve_mib", "resident_budget_gib",
                "expert_cache", "prompt_cache", "reasoning_effort")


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
        self.cfg = manager.config.get("dashboard", {})
        self.original = {
            k: m
            for k, m in manager.models.items()
            if "/" not in k
            and (m.start_command or m.basalt)
            and urlsplit(m.endpoint).hostname in ("localhost", "127.0.0.1")
            and urlsplit(m.endpoint).port
        }
        self.saved = {}
        self.profile_saved = {}
        self.events.add("Dashboard connected to Orchestra")

    def _stage_display(self, data, name, value):
        if value == name:
            value = None
        if value:
            validate_profile_name(value, self.manager)
        names = data.setdefault("dashboard_state", {}).setdefault("display_names", {})
        if value:
            names[name] = value
        else:
            names.pop(name, None)

    def update_auto(self, params, profile=None):
        names = text_models(self.manager)
        if (
            params.execution_model_id not in names
            or params.compaction_model_id not in names
            or any(mid is not None and mid not in names for mid in (params.milestone_model_id, params.verifier_model_id))
            or any(layer.model_id not in names for layer in params.layers)
        ):
            raise ValueError("Select registered text models.")
        values = params.model_dump(exclude_none=True)
        data = document(self.manager)
        if "display_name" in params.model_fields_set:
            self._stage_display(data, profile or "auto", params.display_name)
            values.pop("display_name", None)
        section = data.setdefault("auto_compact", {})
        if not isinstance(section, dict):
            section = {}
        if profile in (None, "auto"):
            # Legacy layout: keep the default profile flat at the top level.
            for field in ("display_name", "milestone_model_id", "verifier_model_id"):
                section.pop(field, None)
            data["auto_compact"] = {**section, **values}
        else:
            if profile not in profiles_config(self.manager):
                raise ValueError("Unknown reasoning profile.")
            section[profile] = values
            data["auto_compact"] = section
        save(self.manager, data)
        self.profile_saved.pop(profile, None)
        self.events.add(
            "Saved "
            + (f"profile {profile} " if profile not in (None, "auto") else "Auto Compact ")
            + "settings"
        )

    async def create_profile(self, name, profile=None, display_name=None):
        """Clone the default profile into a new named auto-mode profile."""
        profile = profile or "auto"
        async with self.manager._request_lock:
            validate_profile_name(name, self.manager)
            source = profile_config(self.manager, profile)
            data = document(self.manager)
            section = data.setdefault("auto_compact", {})
            if not isinstance(section, dict):
                raise ValueError("Invalid auto_compact section.")
            section[name] = source.model_dump(exclude_none=True, exclude={"display_name"})
            if display_name:
                self._stage_display(data, name, display_name)
            save(self.manager, data)
            self.events.add("Created reasoning profile " + name)

    async def rename_profile(self, name, new, **changes):
        async with self.manager._request_lock:
            validate_profile_name(new, self.manager, current=name)
            data = document(self.manager)
            section = data.get("auto_compact")
            section = section if isinstance(section, dict) else {}
            if name == new and name in profiles_config(self.manager):
                pass
            elif name in section and name in profiles_config(self.manager):
                if new in section and new not in LEGACY:
                    raise ValueError("Profile already exists.")
                moved = section.pop(name)
                section[new] = moved
            elif name in LEGACY:
                # Renaming the built-in auto profile moves its flat settings into
                # a named section. The reserved IDs fall back to engine defaults.
                if name != "auto" or new in section:
                    raise ValueError("Unknown profile.")
                flat = {k: v for k, v in section.items() if not isinstance(v, dict)}
                if not flat:
                    raise ValueError("The default profile has no settings to rename.")
                section[new] = flat
                for key in flat:
                    section.pop(key, None)
            else:
                raise ValueError("Unknown profile.")
            state = data.setdefault("dashboard_state", {})
            names = state.get("display_names")
            if isinstance(names, dict) and name in names:
                names[new] = names.pop(name)
            if "display_name" in changes:
                self._stage_display(data, new, changes["display_name"])
            save(self.manager, data)
            self.events.add(f"Renamed reasoning profile {name} to {new}")

    async def delete_profile(self, name):
        async with self.manager._request_lock:
            data = document(self.manager)
            section = data.get("auto_compact")
            if name in LEGACY or name not in profiles_config(self.manager):
                raise ValueError("Unknown profile.")
            section.pop(name)
            state = data.setdefault("dashboard_state", {})
            names = state.get("display_names") if isinstance(state.get("display_names"), dict) else {}
            names.pop(name, None)
            save(self.manager, data)
            self.events.add("Deleted reasoning profile " + name)

    async def set_display_name(self, name, value):
        async with self.manager._request_lock:
            data = document(self.manager)
            if name not in profiles_config(self.manager):
                raise ValueError("Unknown profile.")
            self._stage_display(data, name, value)
            save(self.manager, data)
            self.events.add(
                ("Set display name for " if value else "Cleared display name for ") + name
            )

    def restore(self):
        data = document(self.manager)
        state = data.get("dashboard_state", {})
        if state.get("version") == 1:
            self.created = set(state.get("created", []))
            baselines = state.get("originals", {})
            for name, spec in baselines.items():
                if name in self.original:
                    self.original[name] = ModelRegistry(
                        {name: spec}, self.manager.request_timeout
                    ).get(name)
            for name in self.created | baselines.keys():
                if name in self.original:
                    profile = self.initial(name, self.manager.models[name])
                    if profile:
                        self.saved[name] = profile
            return
        if not any(p.exists() for p in (self.auto_path, self.path)):
            return
        if self.auto_path.exists() and "auto_compact" not in data:
            data["auto_compact"] = AutoCompact.model_validate_json(
                self.auto_path.read_text()
            ).model_dump()
        files = catalog(self.root)
        if self.path.exists():
            for name, item in json.loads(self.path.read_text()).items():
                if isinstance(item, dict) and item.get("created") is True:
                    self._register(
                        name, Profile.model_validate(item.get("profile")), files
                    )
                elif name in self.original:
                    profile = Profile.model_validate(item)
                    self.manager.replace_model(self.definition(name, profile, files))
                    self.saved[name] = profile.model_dump()
                else:
                    continue
                self.stage_model(data, name, self.manager.models[name])
        data.setdefault("dashboard_state", {})["version"] = 1
        save(self.manager, data)
        self.events.add("Migrated dashboard settings to config.yaml")

    def stage_model(self, data, name, model):
        specs = data.setdefault("models", {})
        state = data.setdefault("dashboard_state", {})
        originals = state.setdefault("originals", {})
        state["created"] = sorted(self.created)
        if name not in self.created:
            originals.setdefault(name, deepcopy(specs[name]))
        spec = specs.setdefault(name, {})
        spec.update(
            engine=model.engine,
            endpoint=model.endpoint,
            defaults=model.defaults,
            persistent=model.persistent,
            idle_timeout_seconds=model.idle_timeout_seconds,
            reserves_gpu=model.reserves_gpu,
            health_path=model.health_path,
        )
        spec.pop("basalt", None)
        spec.pop("start_command", None)
        if model.basalt:
            spec["basalt"] = model.basalt
            spec.pop("cpu_only", None)
        else:
            spec["start_command"] = model.start_command
            spec["cpu_only"] = self.saved[name]["layers"] == 0

    def _persist(self, name):
        data = document(self.manager)
        state = data.setdefault("dashboard_state", {})
        state["version"] = 1
        if name in self.saved:
            self.stage_model(data, name, self.manager.models[name])
        else:
            data["models"][name] = state["originals"].pop(name)
        save(self.manager, data)

    @staticmethod
    def references(data, name):
        for section, fields in {
            "auto_compact": PROFILE_MODEL_FIELDS,
            "gateway": ("classifier_model",),
        }.items():
            for field in fields:
                if data.get(section, {}).get(field) == name:
                    yield data[section], field
        base = data.get("auto_compact", {})
        for config in [base, *(v for v in base.values() if isinstance(v, dict))]:
            if config is not base:
                for field in PROFILE_MODEL_FIELDS:
                    if config.get(field) == name:
                        yield config, field
            for layer in config.get("layers", []):
                if layer["model_id"] == name:
                    yield layer, "model_id"
        for route in data.get("routes", {}).values():
            if route.get("model") == name:
                yield route, "model"

    async def rename(self, name, new):
        m = self.manager
        async with m._request_lock:
            if name not in self.original:
                raise ValueError("Unknown managed model.")
            self.validate_name(new)
            # Renaming would let the new singular model ID shadow a reasoning
            # profile (auto modes) or route alias with the same name.
            if new in profiles_config(self.manager) and new not in LEGACY:
                raise ValueError(
                    'An auto mode named "' + new + '" already exists. '
                    "A singular model ID cannot reuse an auto-mode name."
                )
            if new in singular_model_ids(self.manager) and new not in profiles_config(self.manager):
                raise ValueError(
                    'A route or model named "' + new + '" already exists. '
                    "A singular model ID cannot reuse a route name."
                )
            data = document(m)
            data["models"][new] = data["models"].pop(name)
            for section, field in self.references(data, name):
                section[field] = new
            state = data.get("dashboard_state", {})
            if name in state.get("originals", {}):
                state["originals"][new] = state["originals"].pop(name)
            if name in self.created:
                state["created"] = sorted((self.created - {name}) | {new})

            def renamed(model):
                return replace(
                    model,
                    name=new,
                    upstream_model=model.upstream_model
                    if "upstream_model" in data["models"][new]
                    else new,
                )

            current = renamed(m.models[name])
            await m.unload_model(name)
            save(m, data)
            m.remove_model(name)
            m.add_model(current)
            self.original[new] = renamed(self.original.pop(name))
            if name in self.saved:
                self.saved[new] = self.saved.pop(name)
            if name in self.created:
                self.created.remove(name)
                self.created.add(new)
            self.events.add(f"Renamed {name} to {new}")

    def validate_name(self, name):
        m = self.manager
        reserved = {
            "auto",
            "gateway",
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

    def _register(self, name, profile, files):
        self.validate_name(name)
        m = self.manager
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
                self._persist(name)
            except (ValueError, OSError):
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
        if old.engine == FORK:
            defaults.pop("min_p", None)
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
            fork = p.variant == FORK
            key = "abliter8" if fork else "basalt"
            prior = old.basalt if old.engine == p.variant else {}
            binary = FORK_ROOT + "/bin/basalt" if fork else "basalt"
            options = {"fit-max-tokens": True}
            settings = {
                "executable": self.cfg.get(key + "_executable", prior.get("executable", binary)),
                "model_path": str(path),
                "max_context": p.context,
                "gpu": p.gpu,
                "kv": p.kv,
                "model_options": options,
            }
            arch, engines = pack_info(path)
            if p.variant not in engines:
                if FORK in engines:
                    raise ValueError("This pack requires Basalt (Abliter8 Fork).")
                raise ValueError("Unknown Basalt pack architecture or invalid metadata.")
            if arch == "mistral5":
                if p.kv not in ("fp8", "int8") or p.context < 1024:
                    raise ValueError("Mistral 5 requires FP8 or INT8 and at least 1024 context tokens.")
            if p.vision:
                options["vision"] = "dynamic"
            if fork:
                for field in FORK_OPTIONS:
                    value = getattr(p, field)
                    if value is not None:
                        options[field.replace("_", "-")] = value
                if p.min_p is not None:
                    defaults["min_p"] = p.min_p
                if p.ablate:
                    sidecar = (path.parent / p.ablate).resolve()
                    if (arch != "mistral5" or sidecar.parent != path.parent
                            or sidecar.name != p.ablate or sidecar.suffix != ".safetensors"
                            or not sidecar.is_file()):
                        raise ValueError("Choose an adjacent Mistral 5 .safetensors sidecar filename.")
                    options["ablate"] = str(sidecar)
                    options["ablate-mode"] = "all"
            cwd = self.cfg.get(key + "_directory", prior.get("working_directory"))
            if cwd:
                settings["working_directory"] = cwd
            if not shutil.which(os.path.expanduser(settings["executable"])):
                raise ValueError(
                    f"{p.variant} unavailable. Check dashboard.{key}_executable."
                )
            return replace(base, engine=p.variant, start_command=None, basalt=settings)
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

    async def delete(self, name, *, created_only=False):
        m = self.manager
        async with m._request_lock:
            if name not in self.original or (created_only and name not in self.created):
                raise ValueError("Unknown managed model.")
            data = document(m)
            routes = data.get("routes", {})
            if routes.get(name, {}).get("model") == name:
                del routes[name]
            blockers = []
            for section, field in self.references(data, name):
                owner = next(
                    (key for key, value in data.items() if value is section), None
                )
                if field == "model_id":
                    profile = next(
                        (k for k, v in (data.get("auto_compact") or {}).items()
                         if isinstance(v, dict) and section in (v.get("layers") or [])),
                        None,
                    )
                    owner = (
                        f"auto_compact.{profile}.layers[{section['name']}]"
                        if profile and profile not in LEGACY
                        else f"auto_compact.layers[{section['name']}]"
                    )
                elif owner is None and field in PROFILE_MODEL_FIELDS:
                    # Only flat settings belong to the built-in profile; nested
                    # sections are named auto modes whose IDs must also block
                    # a model rename (resolve_model never sees them).
                    profile = next(
                        (key for key, value in data.get("auto_compact", {}).items()
                         if isinstance(value, dict) and value is section),
                        None,
                    )
                    owner = (
                        f"auto_compact.{profile}"
                        if profile and profile not in LEGACY
                        else "auto_compact"
                    )
                if owner is None:
                    alias = next(
                        (key for key, value in routes.items() if value is section), None
                    )
                    owner = f"routes.{alias}"
                blockers.append(f"{owner}.{field}")
            if blockers:
                raise ValueError(
                    "Reassign before deleting this ID: " + ", ".join(blockers)
                )
            del data["models"][name]
            state = data.get("dashboard_state", {})
            state.get("originals", {}).pop(name, None)
            if name in self.created:
                state["created"] = sorted(self.created - {name})
            await m.unload_model(name)
            save(m, data)
            m.remove_model(name)
            self.original.pop(name)
            self.saved.pop(name, None)
            self.created.discard(name)
            self.events.add("Deleted model ID " + name)

    async def apply(self, name, profile, load=False):
        # Older dashboards used the reset endpoint to remove newly created IDs.
        if profile is None and name in self.created:
            return await self.delete(name, created_only=True)
        m = self.manager
        async with m._request_lock:
            if name not in self.original:
                raise ValueError("Unknown managed model.")
            if profile is None and name not in self.saved:
                return
            old = m.models[name]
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
                self._persist(name)
            except BaseException:
                self.saved = previous
                await m.unload_model(name)
                m.replace_model(old)
                self.events.add("Change rolled back for " + name)
                raise
            self.events.add(
                ("Saved settings for " if profile else "Restored YAML for ") + name
            )

    def initial(self, name, model=None):
        model = model or self.original[name]
        if model.is_basalt:
            cfg = model.basalt
            path = cfg.get("model_path", "")
            values = dict(
                context=cfg.get("max_context", 8192),
                gpu=cfg.get("gpu", 0),
                kv=cfg.get("kv", "int8"),
                vision=cfg.get("model_options", {}).get("vision") not in (None, "off", False),
                variant=model.engine,
            )
            if model.engine == FORK:
                options = cfg.get("model_options", {})
                for field in FORK_OPTIONS:
                    value = options.get(field.replace("_", "-"))
                    if value != "auto":
                        values[field] = value
                values["min_p"] = model.defaults.get("min_p")
                if options.get("ablate"):
                    values["ablate"] = Path(options["ablate"]).name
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
        for key in ("temperature", "top_k", "top_p"):
            if key in model.defaults:
                values[key] = model.defaults[key]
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
        names = display_names(self.manager)
        profiles = {}
        for profile in profiles_config(self.manager):
            try:
                config = profile_config(self.manager, profile)
                entry = dict(
                    display_name=names.get(profile) or config.display_name or profile,
                    custom=profile in self.profile_saved,
                    built_in=profile in LEGACY,
                    layers=len(config.layers),
                    enabled=config.enabled,
                    compaction_model_id=config.compaction_model_id,
                    execution_model_id=config.execution_model_id,
                    layers_detail=[
                        {"name": layer.name, "model_id": layer.model_id}
                        for layer in config.layers
                    ],
                )
            except Exception:
                # One invalid profile must not break the whole dashboard state.
                entry = dict(
                    display_name=names.get(profile) or profile,
                    custom=profile in self.profile_saved,
                    built_in=profile in LEGACY,
                    layers=0,
                    enabled=None,
                    compaction_model_id=None,
                    execution_model_id=None,
                    layers_detail=[],
                    error="Invalid profile settings",
                )
            profiles[profile] = entry
        return dict(
            slots=slots,
            max_reasoning_layers=MAX_REASONING_LAYERS,
            auto_compact=settings(self.manager).model_dump(),
            profiles=profiles,
            text_models=text_models(self.manager),
            key_rotated=bool(self.manager.api_digest),
            **(inventory or self.inventory()),
        )
