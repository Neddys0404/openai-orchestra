"""Model-local measurements and conservative compaction cost estimates."""

import asyncio
import shutil
import subprocess
from dataclasses import dataclass


def observe(state, key, sample):
    state[key] = 0.75 * state.get(key, sample) + 0.25 * sample


def free_memory():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=0.5,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return min(int(line) for line in result.splitlines())
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


@dataclass
class Decision:
    run: bool
    reason: str
    benefit: float | None = None


async def evaluate(manager, cfg, total, eligible):
    if not cfg.enabled:
        return Decision(False, "disabled")
    if not eligible:
        return Decision(False, "no_eligible_text")
    if total < cfg.min_prompt_tokens:
        return Decision(False, "below_minimum_threshold")
    name, target = cfg.compaction_model_id, cfg.execution_model_id
    if cfg.policy == "always":
        return Decision(True, "always")
    model = manager.registry.get(name)
    state = manager.states.get(name, {})
    execution = manager.states.get(target, {})
    if cfg.policy == "when_loaded":
        ready = await manager.is_running(name)
        return Decision(ready, "already_loaded" if ready else "not_loaded")

    managed = bool(model.start_command or model.basalt)
    loaded = state.get("state") == "ready"
    warm_target = execution.get("state") == "ready"
    gpu = managed and not manager.config["models"].get(name, {}).get("cpu_only")
    # Estimate only incremental costs. A cold execution model is needed either way.
    ratio = state.get("compact_ratio", 0.25)
    saved = eligible * ratio / execution.get("prefill_tps", 500)
    cost = eligible / state.get("compact_tps", 100)
    if not loaded and managed and name != target:
        cost += state.get("startup_seconds", 30)
        if gpu and warm_target:
            cost += execution.get("startup_seconds", 30)
    benefit = saved - cost
    if gpu and not loaded and name != target:
        if warm_target or any(
            k != name and p.poll() is None for k, p in manager._processes.items()
        ):
            return Decision(False, "avoid_model_switch", benefit)
        if benefit > 0:
            free = await asyncio.to_thread(free_memory)
            if free is None or free < state.get("gpu_mib", 8192):
                return Decision(False, "insufficient_or_unknown_vram", benefit)
    if ratio * 100 < cfg.min_reduction_percent or benefit <= 0:
        return Decision(False, "estimated_overhead", benefit)
    return Decision(True, "estimated_savings", benefit)
