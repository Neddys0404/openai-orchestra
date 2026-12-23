"""Fixed destinations and dashboard-visible orchestration options."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AUTO = {"auto", "gateway", None, ""}


def prompt(name):
    return (Path(__file__).parents[1] / "prompts" / f"{name}.txt").read_text().strip()


STRUCTURED = prompt("structured")


class Options(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )
    debug_logging: bool = False


MAX_REASONING_LAYERS = 16


class ReasoningLayer(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )
    name: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    temperature: float = Field(0.2, ge=0, le=2)
    max_tokens: int = Field(1024, ge=1)
    timeout_seconds: float = Field(120, gt=0, le=86400)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=0)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    seed: int | None = None


class AutoCompact(Options):
    image_to_text: bool = False
    layers: list[ReasoningLayer] = Field(default_factory=list, max_length=MAX_REASONING_LAYERS)
    enabled: bool = True
    compaction_model_id: str
    execution_model_id: str
    min_prompt_tokens: int = Field(2048, ge=0)
    min_reduction_percent: float = Field(20, ge=0, le=100)
    policy: Literal["always", "when_loaded", "adaptive"] = "adaptive"
    temperature: float = Field(0.1, ge=0, le=2)
    timeout_seconds: float = Field(60, gt=0, le=86400)
    fallback_to_original: bool = True
    system_prompt: str = Field(prompt("compact"), min_length=1)


class ImageToolSettings(Options):
    universal: bool = True
    invocation_mode: Literal["automatic", "native", "structured"] = "automatic"
    system_prompt: str = Field(prompt("image"), min_length=1)
    max_images: int = Field(1, ge=1, le=8)


def text_models(manager):
    return [
        name
        for name in manager.registry.names()
        if name not in AUTO
        and manager.config.get("models", {}).get(name, {}).get("text_generation", True)
    ]


def image_options(section):
    # Keep previous opt-outs effective until an explicit dashboard save.
    values = dict(section)
    if values.pop("model_initiated", None) is False:
        values["universal"] = False
    values.pop("intent_detection", None)
    values.pop("detection_model_id", None)
    return values


def settings(manager):
    config = manager.config
    names = text_models(manager)
    legacy = config.get("gateway", {}).get("classifier_model")
    default = config.get("routes", {}).get("chat", {}).get("model") or next(
        (n for n in names if n != legacy), legacy or ""
    )
    auto = {
        "execution_model_id": default,
        "compaction_model_id": legacy or default,
        **config.get("auto_compact", {}),
    }
    image = image_options(config.get("image_generation", {}))
    if auto.get("fallback_to_original", True) and not isinstance(
        auto.get("compaction_model_id"), str
    ):
        auto["compaction_model_id"] = ""
    return AutoCompact(**auto), ImageToolSettings(
        **{k: image[k] for k in ImageToolSettings.model_fields if k in image}
    )


class RouterManager:
    def __init__(self, routes, registry):
        self.routes = routes
        self.registry = registry

    def resolve_model(self, name):
        target = self.routes.get(name, {}).get("model", name)
        if name in AUTO or target in AUTO:
            raise ValueError("Recursive auto destination")
        self.registry.get(target)
        return target
