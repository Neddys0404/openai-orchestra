"""Transport probes and launch plans. ModelManager owns all process lifetimes."""

import json
import os
import struct
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit


FORK = "basalt-abliter8"
FORK_ROOT = "/opt/basalt-abliter8"


# Chat dialects in the two pinned releases. Standalone GGUF uses llama.cpp.
COMMON_ARCHES = frozenset({
    "deepseek41", "gemma4", "ernie55", "glm5next", "glm5-next", "hy4flash",
    "hy_v4_flash", "inkling2", "qwen4exp", "qwen35", "qwen35moe",
})
FORK_ARCHES = {"mistral5", "museglimmer"}


def pack_info(path):
    """Cache only the compatibility result, invalidating it when the file changes."""
    try:
        stat = path.stat()
        return _pack_info(path, stat.st_ino, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, AttributeError, TypeError, RecursionError):
        return None, ()


@lru_cache(maxsize=256)
def _pack_info(path, inode, mtime, length):
    with path.open("rb") as stream:
        if stream.read(12) != b"BASALTMF\x02\0\0\0":
            return None, ()
        count = int.from_bytes(stream.read(4), "little")
        stream.seek(64)
        for _ in range(min(count, 512)):
            row = stream.read(128)
            if len(row) != 128:
                break
            if row[:5] != b"meta\0":
                continue
            offset, size = struct.unpack_from("<QQ", row, 64)
            if offset + size > length or size > 64 * 1024 * 1024:
                break
            stream.seek(offset)
            meta = json.loads(stream.read(size))
            arch = meta.get("arch") or meta.get("gguf_kv", {}).get("general.architecture")
            if arch in FORK_ARCHES:
                return arch, (FORK,)
            if arch not in COMMON_ARCHES:
                break
            name = str(meta.get("name", "")).upper()
            if ("EXL3" in name or "FITQ" in name or "exl3_codebook" in meta
                    or any(str(t.get("type", "")).upper().startswith(("EXL3", "FITQ"))
                           for t in meta.get("tensors", {}).values())):
                return arch, (FORK,)
            return arch, ("basalt", FORK)
    return None, ()


def architecture(path):
    return pack_info(path)[0]


async def probe(model, client):
    if not model.is_basalt:
        response = await client.get(model.endpoint + model.health_path)
        if response.status_code in (401, 403):
            raise RuntimeError("Upstream authentication failed")
        return ("ready" if response.is_success else "unavailable"), None

    health = await client.get(model.endpoint.removesuffix("/v1") + "/health")
    if health.status_code in (401, 403):
        raise RuntimeError("Basalt authentication failed")
    h = health.json()
    if h.get("service") != "basalt":
        return "wrong server", None
    if h.get("status") == "starting":
        return "starting", None
    percent = h.get("percent")
    status = await client.get(model.endpoint + "/status")
    if status.status_code in (401, 403):
        raise RuntimeError("Basalt authentication failed")
    status.raise_for_status()
    data = status.json()
    # /v1/status embeds the same rows as /v1/models.
    alias = model.upstream_model
    row = next((r for r in data["models"] if r["id"] == alias), None)
    if not row:
        return "alias mismatch", None
    state = row["status"]["value"]
    if state == "failed":
        return "failed", None
    if h.get("loading") or data.get("loading") or state == "loading":
        return "loading", percent
    if data.get("model") != alias or h.get("model") != alias:
        return "alias mismatch", None
    if data.get("asleep") or row.get("asleep"):
        return "asleep", None
    if (
        health.is_success
        and h.get("status") == "ok"
        and state == "loaded"
        and data.get("loaded") is True
        and h.get("loaded") is True
    ):
        return "ready", None
    return "unloaded", None


def launch(model, directory):
    cfg = model.basalt
    options = {}
    fork = model.engine == FORK
    if model.is_basalt:
        if cfg.get("working_directory"):
            options["cwd"] = Path(cfg["working_directory"]).expanduser().resolve()
        env = os.environ.copy()
        if fork:
            env["HOME"] = str(Path.home() / ".cache" / FORK)
            env["PATH"] = FORK_ROOT + "/bin:" + env.get("PATH", "")
        options["env"] = {**env, **cfg.get("env", {})}
    if model.start_command:
        return model.start_command, dict(
            options, shell=isinstance(model.start_command, str)
        )
    if not model.is_basalt or not cfg:
        raise RuntimeError(f"External model {model.name} unavailable")
    allowed = {
        "working_directory",
        "executable",
        "env",
        "model_path",
        "config_file",
        "host",
        "port",
        "gpu",
        "kv",
        "max_context",
        "extra_args",
        "model_options",
        "server_options",
    }
    if set(cfg) - allowed:
        raise ValueError("Unknown basalt setting")
    url = urlsplit(model.endpoint)
    if url.scheme != "http" or not url.hostname or not url.port or url.path != "/v1":
        raise ValueError("Managed Basalt requires http://host:port/v1")
    cwd = options.get("cwd", Path.cwd())

    def absolute(value):
        return (cwd / Path(value).expanduser()).resolve()

    if "config_file" in cfg:
        if set(cfg) & {
            "model_path",
            "host",
            "port",
            "gpu",
            "kv",
            "max_context",
            "model_options",
            "server_options",
        }:
            raise ValueError("Do not combine config_file with generated settings")
        path = absolute(cfg["config_file"])
        config = json.loads(path.read_text())
        if config.get("version") != 2 or len(config["models"]) != 1:
            raise ValueError("Expected one Basalt v2 model")
        entry = config["models"][0]
        server = config["server"]
    else:
        entry = dict(cfg.get("model_options", {}))
        server = dict(cfg.get("server_options", {}))
        if entry.keys() & {"alias", "model"} or server.keys() & {"port", "host"}:
            raise ValueError("Duplicate Basalt binding")
        entry.update(model=str(absolute(cfg["model_path"])), alias=model.upstream_model)
        for key in ("gpu", "kv", "max_context"):
            native = key.replace("_", "-")
            if key in cfg:
                if native in entry:
                    raise ValueError("Duplicate Basalt option")
                entry[native] = cfg[key]
        server.update(
            host=cfg.get("host", url.hostname), port=cfg.get("port", url.port)
        )
        config = dict(version=2, models=[entry], server=server)
        path = directory / "server.json"
        path.touch(mode=0o600)
        path.write_text(json.dumps(config, allow_nan=False))
    if (server["host"], server["port"], entry["alias"]) != (
        url.hostname,
        url.port,
        model.upstream_model,
    ):
        raise ValueError("Basalt endpoint or alias mismatch")
    if not (path.parent / entry["model"]).is_file():
        raise ValueError("Missing Basalt model file")
    if not fork and architecture(path.parent / entry["model"]) == "mistral5":
        raise RuntimeError("Mistral 5 requires Basalt (Abliter8 Fork) instead of original v0.8.0")
    reserved = {
        "idle-sleep",
        "idle-unload",
        "api-key",
        "api-key-file",
        "max-loaded-models",
        "replicas",
    }
    if any(
        reserved.intersection(section)
        for section in (entry, server, config.get("engine", {}))
    ):
        raise ValueError("Orchestra controls Basalt lifecycle and authentication")
    args = cfg.get("extra_args", [])
    blocked = reserved | set(entry) | set(server) | {"config", "model", "alias"}
    if not isinstance(args, list) or any(
        not isinstance(a, str) or a.split("=")[0].lstrip("-") in blocked for a in args
    ):
        raise ValueError("Invalid or conflicting Basalt extra_args")
    command = [
        os.path.expanduser(cfg.get("executable", FORK_ROOT + "/bin/basalt" if fork else "basalt")),
        "serve",
        "--config",
        str(path),
        *args,
    ]
    if model.api_key_env:
        key = directory / "key"
        key.touch(mode=0o600)
        key.write_text(model.headers()["Authorization"][7:])
        command.extend(["--api-key-file", str(key)])
    return command, options
