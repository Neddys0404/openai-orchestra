"""Select numeric readings only from a managed Basalt server."""

from urllib.parse import urlsplit

import httpx


def summarize(name, metrics, startup):
    hw = metrics.get("hardware") or {}
    live = metrics.get("live") or {}
    row = (metrics.get("requests") or [{}])[0]
    fields = [name]

    def add(label, value, units="", scale=1):
        if isinstance(value, (int, float)):
            fields.append(f"{label} {value * scale:.1f}{units}")

    for gpu in hw.get("gpus", []):
        add("VRAM", gpu.get("mem_used"), " GiB", 2**-30)
    add("RAM", hw.get("ram_used"), " GiB", 2**-30)
    add("Load", startup, "s")
    add("Active", (live.get("slots") or {}).get("active"))
    if row.get("prompt_ms"):
        tokens = row["prompt_tokens"] - (row.get("reused") or 0)
        add("Prompt", tokens * 1000 / row["prompt_ms"], " t/s")
    add("Decode", row.get("decode_tok_s"), " t/s")
    add("First token", row.get("ttft_s"), "s")
    if row.get("drafts_offered"):
        add("Accepted", row["drafts_accepted"] / row["drafts_offered"], "%", 100)
    add("Cache hits", row.get("hit_rate"), "%", 100)
    add("PCIe", row.get("pcie_share"), "%", 100)
    return " · ".join(fields)


async def telemetry(manager, health):
    for name in health["managed_models"]:
        model = manager.models[name]
        if not model.is_basalt or urlsplit(model.endpoint).hostname not in ("localhost", "127.0.0.1", "::1"):
            continue
        try:
            async with httpx.AsyncClient(timeout=0.6, trust_env=False) as client:
                response = await client.get(
                    model.endpoint.removesuffix("/v1") + "/metrics", headers=model.headers()
                )
                response.raise_for_status()
                return summarize(name, response.json(), health["models"][name].get("startup_seconds"))
        except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError, RuntimeError):
            continue
    return ""
