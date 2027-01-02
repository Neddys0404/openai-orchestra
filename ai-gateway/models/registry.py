from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelDefinition:
    name: str
    endpoint: str
    timeout: float = 600.0
    health_path: str = "/models"
    start_command: str | list[str] | None = field(default=None, repr=False)
    startup_timeout: float = 300.0
    persistent: bool = False
    reserves_gpu: bool = False
    engine: str = "remote"
    upstream_model: str = ""
    basalt: dict = field(default_factory=dict, repr=False)
    defaults: dict = field(default_factory=dict)
    idle_timeout_seconds: float | None = None
    api_key_env: str | None = None

    @property
    def is_basalt(self):
        return self.engine in ("basalt", "basalt-abliter8")

    def headers(self):
        if not self.api_key_env:
            return {}
        key = os.getenv(self.api_key_env)
        if not key:
            raise RuntimeError(f"Missing upstream credential for {self.name}")
        return {"Authorization": f"Bearer {key}"}

    def prepare(self, payload):
        body = {**self.defaults, **payload, "model": self.upstream_model or self.name}
        if self.is_basalt and body.get("n") not in (None, 1):
            raise ValueError("Basalt supports only n=1")
        return body

    def __post_init__(self):
        if self.engine not in ("remote", "llama.cpp", "basalt", "basalt-abliter8") or (
            self.engine == "remote" and self.start_command
        ):
            raise ValueError(f"Invalid engine or startup command for {self.name}")
        if not isinstance(self.defaults, dict) or set(self.defaults).intersection(
            {"model", "stream", "messages", "prompt"}
        ):
            raise ValueError(f"Invalid defaults for {self.name}")
        if not isinstance(self.basalt, dict) or (
            self.basalt and not self.is_basalt
        ):
            raise ValueError("basalt settings require a Basalt engine")
        if self.idle_timeout_seconds is not None and (
            not isinstance(self.idle_timeout_seconds, (int, float))
            or self.idle_timeout_seconds < 0
        ):
            raise ValueError("Invalid idle timeout")
        if self.timeout <= 0 or self.startup_timeout <= 0:
            raise ValueError("Model timeouts must be positive")


class ModelRegistry:
    def __init__(self, raw_models: dict[str, Any], default_timeout: float = 600.0):
        self._models = {
            name: ModelDefinition(
                name=name,
                engine=spec.get(
                    "engine", "llama.cpp" if spec.get("start_command") else "remote"
                ),
                upstream_model=spec.get("upstream_model", name),
                basalt=spec.get("basalt", {}),
                defaults=spec.get("defaults", {}),
                idle_timeout_seconds=spec.get("idle_timeout_seconds"),
                api_key_env=spec.get("api_key_env"),
                endpoint=spec["endpoint"].rstrip("/"),
                timeout=float(spec.get("timeout", default_timeout)),
                health_path=spec.get("health_path", "/models"),
                start_command=spec.get("start_command"),
                startup_timeout=float(spec.get("startup_timeout", 300)),
                persistent=bool(spec.get("persistent", False)),
                reserves_gpu=bool(spec.get("reserves_gpu", False)),
            )
            for name, spec in raw_models.items()
        }

    def get(self, name: str) -> ModelDefinition:
        try:
            return self._models[name]
        except KeyError as error:
            raise ValueError(f"Model '{name}' is not configured.") from error

    def add(self, model: ModelDefinition):
        if model.name in self._models:
            raise ValueError("Model ID already exists")
        self._models[model.name] = model

    def remove(self, name: str):
        del self._models[name]

    def replace(self, model: ModelDefinition) -> None:
        self.get(model.name)
        self._models[model.name] = model

    def names(self) -> list[str]:
        return list(self._models)
