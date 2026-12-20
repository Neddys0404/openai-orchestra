"""Validated dashboard settings. Only explicitly editable fields reach the browser."""

import hashlib
import hmac
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from managers.router_manager import ImageToolSettings, text_models, image_options
from tools.internal import available, compatibility

from .config import document, save


def state_directory():
    return Path(
        os.getenv(
            "ORCHESTRA_STATE_DIR", Path(__file__).resolve().parents[1] / ".dashboard"
        )
    )


def write_json(path, data):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()


def restore_key(manager, directory):
    path = directory / "credential.json"
    if path.exists():
        digest = json.loads(path.read_text())["digest"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise RuntimeError("Invalid saved API key digest")
        manager.api_digest = digest


def rotate_key(control, secret, admin):
    if not isinstance(secret, str) or not re.fullmatch(r"[!-~]{24,256}", secret):
        raise ValueError("Use 24–256 printable ASCII characters without spaces.")
    manager = control.manager
    digest = fingerprint(secret)
    if (
        hmac.compare_digest(secret.encode(), admin.encode())
        or digest == manager.api_digest
        or secret == manager.config["gateway"].get("api_key")
    ):
        raise ValueError(
            "Choose a new client key distinct from the existing credentials."
        )
    write_json(control.state_dir / "credential.json", {"digest": digest})
    manager.api_digest = digest
    control.events.add("Client API key rotated")


class ImageParameters(ImageToolSettings):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str | None = None
    engine: Literal["sd-cli"] = "sd-cli"
    steps: int = Field(40, ge=1, le=500)
    cfg_scale: float = Field(2.5, ge=0, le=100)
    flow_shift: float = Field(3, gt=0, le=100)
    sampling_method: str = Field("euler", pattern=r"^[a-z0-9][a-z0-9_+.-]{0,48}$")
    timeout_seconds: int = Field(900, ge=1, le=86400)
    threads: int | None = Field(None, ge=1, le=1024)
    max_vram_gib: float | None = Field(None, ge=0, le=4096)
    auto_fit: bool | None = None
    cpu_only: bool = False
    offload_to_cpu: bool = False
    clip_on_cpu: bool = False
    vae_on_cpu: bool = False
    allowed_sizes: list[str] = Field(
        default_factory=lambda: ["1024x1024"], min_length=1, max_length=32
    )

    @field_validator("allowed_sizes")
    @classmethod
    def sizes(cls, values):
        for size in values:
            if not re.fullmatch(r"[1-9]\d{1,3}x[1-9]\d{1,3}", size) or any(
                not 64 <= int(n) <= 4096 or int(n) % 8 for n in size.split("x")
            ):
                raise ValueError(
                    "Use WIDTHxHEIGHT, with multiples of 8 from 64 to 4096."
                )
        return list(dict.fromkeys(values))


SAMPLERS = "euler euler_a heun dpm2 dpm++2s_a dpm++2m dpm++2mv2 ipndm ipndm_v lcm ddim_trailing tcd res_multistep res_2s er_sde euler_cfg_pp euler_a_cfg_pp euler_ge dpm++2m_sde dpm++2m_sde_bt lms".split()


class ImageSettings:
    def __init__(self, manager, directory):
        self.manager = manager
        self.config = manager.config.get("image_generation", {})
        self.original = self.config.copy()
        self.path = directory / "images.json"

    def snapshot(self):
        if not self.config.get("enabled"):
            return None
        fields = ImageParameters.model_fields
        params = ImageParameters().model_dump()
        params.update(
            {k: v for k, v in image_options(self.config).items() if k in fields}
        )
        return {
            "model": self.config.get("model", "Images"),
            "params": params,
            "available": available(self.config),
            "models": list(
                dict.fromkeys(
                    [self.config.get("model"), *self.config.get("aliases", [])]
                )
            ),
            "compatibility": {
                name: compatibility(
                    self.manager.config["models"][name], params["invocation_mode"]
                )
                for name in text_models(self.manager)
            },
            "samplers": list(
                dict.fromkeys(
                    [*SAMPLERS, self.original.get("sampling_method", "euler")]
                )
            ),
            "custom": "image_original"
            in self.manager.config.get("dashboard_state", {}),
        }

    def stage(self, data, values):
        section = data.setdefault("image_generation", self.config.copy())
        state = data.setdefault("dashboard_state", {})
        state["version"] = 1
        state.setdefault(
            "image_original",
            {
                k: v
                for k, v in image_options(section).items()
                if k in ImageParameters.model_fields
            },
        )
        migrated = image_options(section)
        section.clear()
        section.update(migrated)
        state["image_original"] = image_options(state["image_original"])
        section.update(values)

    def update(self, params):
        if not self.config.get("enabled"):
            raise ValueError("Image generation is disabled in config.yaml.")
        data = document(self.manager)
        if params is None:
            original = data.get("dashboard_state", {}).pop("image_original", None)
            if original is None:
                return
            for key in ImageParameters.model_fields:
                data["image_generation"].pop(key, None)
            section = data["image_generation"]
            if "model" not in original:
                original["model"] = self.config.get("model")
            section.update(image_options(original))
            section["aliases"] = [
                n for n in self.snapshot()["models"] if n != section["model"]
            ]
        else:
            if params.sampling_method not in self.snapshot()["samplers"]:
                raise ValueError("Unsupported sampler.")
            values = params.model_dump()
            if params.model is None:
                values.pop("model")
            elif params.model not in self.snapshot()["models"]:
                raise ValueError("Select a configured image ID.")
            elif params.model != self.config.get("model"):
                values["aliases"] = [
                    n for n in self.snapshot()["models"] if n != params.model
                ]
            self.stage(data, values)
        save(self.manager, data)
