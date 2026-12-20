from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class ImageJob:
    command: list[str]
    environment: dict[str, str]
    output_file: Path
    log_file: Path
    timeout_seconds: float


def validate_png(path, size):
    """Check chunk framing, dimensions and CRCs before publishing a signed link."""
    invalid = RuntimeError("Invalid generated PNG.")
    with path.open("rb") as file:
        if file.read(8) != bytes.fromhex("89504e470d0a1a0a"):
            raise invalid
        first, pixels = True, False
        while True:
            header = file.read(8)
            if len(header) != 8:
                raise invalid
            length, kind = struct.unpack(">I4s", header)
            if length > 128 * 1024 * 1024:
                raise invalid
            data = file.read(length)
            if len(data) != length or file.read(4) != struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))):
                raise invalid
            if first:
                if kind != b"IHDR" or length != 13:
                    raise invalid
                # sd-cli may pad latent dimensions to the next 16 pixels.
                actual = struct.unpack(">II", data[:8])
                requested = map(int, size.split("x"))
                if any(got not in (n, (n + 15) // 16 * 16) for got, n in zip(actual, requested)):
                    raise invalid
                first = False
            if kind == b"IDAT" and length:
                pixels = True
            if kind == b"IEND":
                if not pixels or length or file.read(1):
                    raise invalid
                return


class ImageGenerator:
    """Builds one configured stable-diffusion.cpp image job without a shell."""

    def __init__(self, config: dict[str, Any]):
        self.config = config

    def _required_path(self, name: str) -> Path:
        value = self.config.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"image_generation.{name} must be configured.")
        path = Path(value).expanduser()
        if not path.is_file():
            raise RuntimeError(f"Configured {name} does not exist: {path}")
        return path

    def output_directory(self) -> Path:
        value = self.config.get("output_directory")
        if not isinstance(value, str) or not value:
            raise ValueError("image_generation.output_directory must be configured.")
        directory = Path(value).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def validate_configuration(self) -> None:
        if not self.config.get("enabled", False):
            return
        if self.config.get("engine","sd-cli")!="sd-cli":
            raise ValueError("Unsupported image engine.")
        sd_cli = self._required_path("sd_cli")
        if not os.access(sd_cli, os.X_OK):
            raise RuntimeError(f"Configured sd_cli is not executable: {sd_cli}")
        for name in ("diffusion_model", "vae", "llm"):
            self._required_path(name)
        self.output_directory()
        allowed_sizes = self.config.get("allowed_sizes", ["1024x1024"])
        if not isinstance(allowed_sizes, list) or not allowed_sizes or not all(isinstance(value, str) for value in allowed_sizes):
            raise ValueError("image_generation.allowed_sizes must be a list of strings.")
        if float(self.config.get("timeout_seconds", 900))<=0:
            raise ValueError("Invalid image timeout.")
        for size in allowed_sizes:
            parts=size.split("x")
            if len(parts)!=2 or any(not 64<=int(n)<=4096 or int(n)%8 for n in parts):
                raise ValueError("Invalid image dimensions.")

    def prepare(self, prompt: str, size: str, negative_prompt: str = "", seed: int | None = None) -> ImageJob:
        if not self.config.get("enabled", False):
            raise ValueError("Image generation is disabled in configuration.")
        if not prompt.strip():
            raise ValueError("'prompt' must not be empty.")
        if len(prompt) > int(self.config.get("max_prompt_characters", 8_000)):
            raise ValueError("'prompt' is too long.")
        allowed_sizes = self.config.get("allowed_sizes", ["1024x1024"])
        if size not in allowed_sizes:
            raise ValueError(f"'size' must be one of: {', '.join(allowed_sizes)}.")

        try:
            width, height = (int(value) for value in size.lower().split("x", 1))
        except (TypeError, ValueError):
            raise ValueError("'size' must be formatted as WIDTHxHEIGHT.") from None
        if width <= 0 or height <= 0:
            raise ValueError("'size' dimensions must be positive.")

        output_directory = self.output_directory()
        log_directory = output_directory / "logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        job_id = f"qwen_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
        output_file = output_directory / f"{job_id}.png"
        log_file = log_directory / f"{job_id}.log"
        command = [
            str(self._required_path("sd_cli")),
            "--diffusion-model", str(self._required_path("diffusion_model")),
            "--vae", str(self._required_path("vae")),
            "--llm", str(self._required_path("llm")),
            "--cfg-scale", str(self.config.get("cfg_scale", 2.5)),
            "--sampling-method", str(self.config.get("sampling_method", "euler")),
            "--steps", str(self.config.get("steps", 40)),
            "-H", str(height),
            "-W", str(width),
            "--flow-shift", str(self.config.get("flow_shift", 3)),
            "-p", prompt,
            "-o", str(output_file),
        ]
        if seed is not None:
            command.extend(["--seed", str(seed)])
        if negative_prompt:
            command.extend(["--negative-prompt", negative_prompt])
        if self.config.get("offload_to_cpu", False):
            command.append("--offload-to-cpu")
        if self.config.get("clip_on_cpu", False):
            command.append("--clip-on-cpu")
        if self.config.get("vae_on_cpu", False):
            command.append("--vae-on-cpu")
        threads = self.config.get("threads")
        if threads is not None:
            command.extend(["--threads", str(threads)])
        environment = os.environ.copy()
        if self.config.get("cpu_only", False):
            environment["CUDA_VISIBLE_DEVICES"] = ""
        else:
            cuda_visible_devices = self.config.get("cuda_visible_devices")
            if cuda_visible_devices is not None:
                environment["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
        if self.config.get("auto_fit") is not None:
            command.extend(["--auto-fit", "on" if self.config["auto_fit"] else "off"])

        if self.config.get("max_vram_gib") is not None:
            command.extend(["--max-vram", str(self.config["max_vram_gib"])])
        return ImageJob(command, environment, output_file, log_file, float(self.config.get("timeout_seconds", 900)))
