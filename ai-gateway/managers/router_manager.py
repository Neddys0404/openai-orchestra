"""Fixed destinations and dashboard-visible orchestration options."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AUTO = {"auto", "gateway", None, ""}
# Legacy profiles. Every other auto-mode name in config.yaml defines a profile.
LEGACY = {"auto", "gateway"}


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


class WorkflowOptions(BaseModel):
    persist_brief: bool = False
    review_milestones: bool = False
    milestone_model_id: str | None = None
    verify_final: bool = False
    verifier_model_id: str | None = None
    correction_attempts: int = Field(1, ge=0, le=2)
    review_timeout_seconds: float = Field(180, gt=0, le=86400)


class AutoCompact(Options, WorkflowOptions):
    display_name: str | None = Field(None, min_length=1, max_length=64)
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


def display_names(manager):
    """Client-friendly route titles. Legacy profiles stay on their reserved names."""
    state = manager.config.get("dashboard_state", {})
    values = state.get("display_names") if isinstance(state.get("display_names"), dict) else {}
    return {name: str(value) for name, value in values.items() if isinstance(value, str) and value.strip()}


def profiles_config(manager):
    """Only nested auto_compact mappings define named modes."""
    base = manager.config.get("auto_compact") or {}
    return ["auto", *(
        name for name, value in base.items()
        if isinstance(name, str) and isinstance(value, dict)
        and name not in LEGACY and name not in AutoCompact.model_fields
    )]


def profile_config(manager, name):
    if name in LEGACY:
        return settings(manager)[0]
    if name not in profiles_config(manager):
        raise ValueError("Unknown reasoning profile.")
    values = {
        key: value for key, value in manager.config["auto_compact"].items()
        if key in AutoCompact.model_fields and key not in ("layers", "display_name") and key not in WorkflowOptions.model_fields
        and not isinstance(value, dict)
    }
    values.update(manager.config["auto_compact"][name])
    return AutoCompact(**values)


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
    section = config.get("auto_compact", {})
    section = section if isinstance(section, dict) else {}
    # Only flat keys belong to the default profile; named profiles are nested dicts.
    auto = {
        "execution_model_id": default,
        "compaction_model_id": legacy or default,
        **{k: v for k, v in section.items() if k in AutoCompact.model_fields and not isinstance(v, dict)},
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
    def __init__(self, routes, registry, manager=None):
        self.routes = routes
        self.registry = registry
        # The live ModelManager enables profile resolution. Tests and standalone
        # routers keep the legacy single-route behavior when it is None.
        self.manager = manager

    def resolve_model(self, name):
        if name not in AUTO and self.manager is not None:
            section = self.manager.config.get("auto_compact")
            if isinstance(section, dict) and name in profiles_config(self.manager):
                try:
                    return profile_config(self.manager, name).execution_model_id
                except Exception:
                    raise ValueError(f"Auto profile '{name}' is invalid.")
        target = self.routes.get(name, {}).get("model", name)
        if name in AUTO or target in AUTO:
            raise ValueError("Recursive auto destination")
        self.registry.get(target)
        return target

    def resolve_display(self, name):
        """Human-readable route title for logs and the dashboard."""
        if self.manager is None:
            return name
        try:
            display = display_names(self.manager)
            if name not in profiles_config(self.manager):
                return name
            if name in display:
                return display[name]
            return profile_config(self.manager, name).display_name or name
        except Exception:
            return name
