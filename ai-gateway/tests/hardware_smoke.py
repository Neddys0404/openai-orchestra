"""Run from ai-gateway with python -m tests.hardware_smoke BASALT_ROOT PACK."""

import asyncio
import os
from pathlib import Path
import socket
import sys
import tempfile
import time

import httpx
import yaml


async def main(root, pack, llama=None, gguf=None):
    with tempfile.TemporaryDirectory() as tmp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        config = Path(tmp) / "test.yaml"
        name = "qwen4-basalt"
        config.write_text(
            yaml.safe_dump(
                {
                    "gateway": {"session_directory": tmp},
                    "models": {
                        name: {
                            "engine": "basalt",
                            "endpoint": f"http://127.0.0.1:{port}/v1",
                            "upstream_model": "qwen4",
                            "idle_timeout_seconds": 1,
                            "basalt": {
                                "working_directory": str(root),
                                "executable": str(root / "bin/basalt"),
                                "model_path": str(pack),
                                "gpu": 0,
                                "max_context": 8192,
                                "kv": "int8",
                            },
                        }
                    },
                }
            )
        )
        if llama and gguf:
            settings = yaml.safe_load(config.read_text())
            settings["models"]["alternate"] = {
                "endpoint": f"http://127.0.0.1:{port}/v1",
                "start_command": [
                    str(llama),
                    "-m",
                    str(gguf),
                    "--port",
                    str(port),
                    "-ngl",
                    "99",
                    "-c",
                    "2048",
                ],
            }
            config.write_text(yaml.safe_dump(settings))
        os.environ["ORCHESTRA_CONFIG"] = str(config)
        from app import app, model_manager as manager

        manager.validate_configuration()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                assert name in [
                    r["id"] for r in (await client.get("/v1/models")).json()["data"]
                ]
                assert not manager._processes
                process = None
                for stream in (False, True):
                    start = time.monotonic()
                    response = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": name,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Reply with the word ready.",
                                }
                            ],
                            "reasoning_effort": "none",
                            "max_tokens": 32,
                            "stream": stream,
                        },
                    )
                    print(
                        "warm" if stream else "cold",
                        round(time.monotonic() - start, 3),
                        response.text[:500],
                        flush=True,
                    )
                    response.raise_for_status()
                    if stream:
                        assert (
                            manager._processes[name] is process
                            and "[DONE]" in response.text
                            and "ready" in response.text.lower()
                            and '"error"' not in response.text
                        )
                    else:
                        process = manager._processes[name]
                        assert (
                            response.json()["model"] == name
                            and "ready"
                            in response.json()["choices"][0]["message"][
                                "content"
                            ].lower()
                        )
                if llama and gguf:
                    for target in ("alternate", name):
                        reply = await client.post(
                            "/v1/chat/completions",
                            json={
                                "model": target,
                                "messages": [
                                    {"role": "user", "content": "Reply ready"}
                                ],
                                "max_tokens": 64,
                                **(
                                    {"reasoning_effort": "none"}
                                    if target == name
                                    else {
                                        "chat_template_kwargs": {
                                            "enable_thinking": False
                                        }
                                    }
                                ),
                            },
                        )
                        print(
                            "switch",
                            target,
                            reply.status_code,
                            reply.text[:250],
                            flush=True,
                        )
                        reply.raise_for_status()
                        assert (
                            reply.json()["choices"][0]["message"]["content"]
                            and process.poll() is not None
                        )
                        process = manager._processes[target]
                await asyncio.sleep(1.1)
                start = time.monotonic()
                await manager.unload_if_idle()
                assert process.poll() is not None and not manager._processes
                print("unloaded", round(time.monotonic() - start, 3))
        finally:
            await manager.shutdown()


if __name__ == "__main__":
    asyncio.run(main(*(Path(a).resolve() for a in sys.argv[1:])))
