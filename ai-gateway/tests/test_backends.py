import asyncio
import json
from pathlib import Path
import struct
import sys
from dataclasses import replace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import yaml

from api import openai
from api.models import ChatCompletionRequest
from llm.client import UpstreamClient
from managers.model_manager import ModelManager
from managers.router_manager import RouterManager
from models.backends import launch, probe


class BackendTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = self.root / "pack file.basalt"
        self.pack.touch()
        path = self.root / "config.yaml"
        self.cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
        path.write_text(
            yaml.safe_dump(
                {
                    "gateway": {"max_concurrent_requests": 1},
                    "models": {
                        "b": {
                            "endpoint": "http://localhost:8123/v1",
                            "engine": "basalt",
                            "upstream_model": "q",
                            "defaults": {"temperature": 0.3},
                            "idle_timeout_seconds": 0,
                            "basalt": {
                                "model_path": str(self.pack),
                                "max_context": 8192,
                            },
                        },
                        "l": {
                            "endpoint": "http://localhost:8124/v1",
                            "startup_timeout": 0.2,
                            "start_command": self.cmd,
                        },
                        "cpu": {
                            "endpoint": "http://localhost:8125/v1",
                            "persistent": True,
                            "start_command": self.cmd,
                        },
                        "r": {"endpoint": "https://external/v1"},
                    },
                }
            )
        )
        self.m = ModelManager(path)
        self.b = self.m.models["b"]
        self.addAsyncCleanup(self.m.shutdown)

    def test_launch_and_legacy(self):
        self.assertEqual(self.m.models["l"].engine, "llama.cpp")
        self.assertEqual(self.m.models["r"].engine, "remote")
        cmd, opts = launch(self.b, self.root)
        self.assertEqual(cmd[:3], ["basalt", "serve", "--config"])
        path = Path(cmd[3])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(
            json.loads(path.read_text()),
            {
                "version": 2,
                "models": [
                    {"model": str(self.pack), "alias": "q", "max-context": 8192}
                ],
                "server": {"host": "localhost", "port": 8123},
            },
        )
        self.b.basalt.clear()
        self.b.basalt["config_file"] = str(path)
        self.assertEqual(launch(self.b, self.root)[0], cmd)
        self.b.basalt["extra_args"] = ["--idle-unload", "5"]
        with self.assertRaises(ValueError):
            launch(self.b, self.root)

    def test_mistral_requires_fork_and_isolated_launch(self):
        meta = b'{"arch":"mistral5"}'
        header = b"BASALTMF" + struct.pack("<II", 2, 1)
        row = b"meta".ljust(64, b"\0") + struct.pack("<QQ", 192, len(meta))
        self.pack.write_bytes(header.ljust(64, b"\0") + row.ljust(128, b"\0") + meta)
        with self.assertRaisesRegex(RuntimeError, "Abliter8"):
            launch(self.b, self.root)
        fork = replace(self.b, engine="basalt-abliter8")
        command, options = launch(fork, self.root)
        self.assertEqual(command[0], "/opt/basalt-abliter8/bin/basalt")
        self.assertTrue(options["env"]["HOME"].endswith("/basalt-abliter8"))
        self.assertEqual(self.b.engine, "basalt")
        with self.assertRaises(ValueError):
            fork.prepare({"n": 2})

    async def test_messages_stream_and_credentials(self):
        from api import auth
        from app import app

        manager = self.m
        manager.config["gateway"]["api_key"] = "test-secret"
        manager.replace_model(replace(self.b, engine="basalt-abliter8"))
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        real = httpx.AsyncClient

        def handler(req):
            self.assertEqual(req.url.path, "/v1/messages")
            self.assertEqual(json.loads(req.content)["model"], "q")
            self.assertNotIn("x-api-key", req.headers)
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                content=b"event: message_stop\ndata: {}\n\n"
            )

        with (
            patch.object(auth, "model_manager", manager),
            patch.object(openai, "model_manager", manager),
            patch.object(manager, "get_endpoint", AsyncMock(return_value=self.b.endpoint)),
            patch.object(httpx, "AsyncClient", side_effect=lambda **kw: real(
                transport=httpx.MockTransport(handler), **kw
            )),
        ):
            async with client:
                body = {"model": "b", "stream": True}
                self.assertEqual((await client.post("/v1/messages", json=body)).status_code, 401)
                result = await client.post("/v1/messages", json=body, headers={"x-api-key": "test-secret"})
                self.assertEqual(result.status_code, 200)
                self.assertIn("message_stop", result.text)
                self.assertFalse(manager._request_lock.locked())

    async def test_readiness(self):
        status = {"value": "loading"}
        data = {
            "service": "basalt",
            "status": "ok",
            "model": "q",
            "loaded": True,
            "models": [{"id": "q", "status": status}],
        }

        def handler(request):
            self.assertIn(request.url.path, ["/health", "/v1/status"])
            return httpx.Response(200, json=data)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for value, result in [
                ("loading", "loading"),
                ("unloaded", "unloaded"),
                ("failed", "failed"),
                ("loaded", "ready"),
            ]:
                status["value"] = value
                self.assertEqual((await probe(self.b, client))[0], result)
            data["asleep"] = True
            self.assertEqual((await probe(self.b, client))[0], "asleep")
            data["models"][0]["id"] = "other"
            self.assertEqual((await probe(self.b, client))[0], "alias mismatch")

    async def test_alias_sampling_text_and_stream(self):
        def handler(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], "q")
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["reasoning_effort"], "none")
            if body.get("stream"):
                return httpx.Response(
                    200,
                    text=': ping\n\ndata: {"model":"q","usage":{}}\n\ndata: [DONE]\n\n',
                )
            return httpx.Response(200, json={"model": "q"})

        client = UpstreamClient(self.m.registry)
        body = {"model": "b", "temperature": 0, "reasoning_effort": "none"}
        real = httpx.AsyncClient
        with patch(
            "llm.client.httpx.AsyncClient",
            side_effect=lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
        ):
            self.assertEqual(
                (await client.text_completion(self.b.endpoint, body, 10))["model"], "b"
            )
            chunks = b"".join(
                [
                    c
                    async for c in client.stream(
                        self.b.endpoint, dict(body, stream=True), 10
                    )
                ]
            )
            self.assertIn(b": ping", chunks)
            self.assertIn(b'"model": "b"', chunks)
            self.assertTrue(chunks.endswith(b"[DONE]\n\n"))

    async def test_stream_rejection(self):
        client = UpstreamClient(self.m.registry)
        real = httpx.AsyncClient
        for content, message in [
            (b'{"error":{"message":"prompt exceeds context"}}', "Upstream HTTP 400: prompt exceeds context"),
            (b"<html>proxy error</html>", "Upstream HTTP 400"),
        ]:
            transport = httpx.MockTransport(lambda req: httpx.Response(400, content=content))
            with patch("llm.client.httpx.AsyncClient", side_effect=lambda **kw: real(transport=transport, **kw)):
                chunks = [chunk async for chunk in client.stream(
                    self.b.endpoint, {"model": "b", "stream": True}, 10
                )]
            data = b"".join(chunks)
            error = json.loads(data.splitlines()[0][6:])["error"]
            self.assertEqual(error["message"], message)
            self.assertEqual(error["type"], "invalid_request_error")
            self.assertTrue(data.endswith(b"[DONE]\n\n"))

    async def test_auto(self):
        router = RouterManager({"coder": {"model": "b"}}, self.m.registry)
        with self.assertRaises(ValueError):
            router.resolve_model("auto")
        self.assertEqual(router.resolve_model("coder"), "b")

    async def test_switch_and_idle_release(self):
        m = self.m

        async def running(name):
            return name in m._processes or name == "r"

        with (
            patch.object(m, "is_running", running),
            patch.object(ModelManager, "_listening", return_value=False),
            patch("managers.model_manager.launch", return_value=(self.cmd, {})),
        ):
            await m.ensure_ready("cpu")
            await asyncio.gather(m.ensure_ready("b"), m.ensure_ready("b"))
            old = m._processes["b"]
            await m.ensure_ready("l")
            self.assertIsNotNone(old.poll())
            await m.ensure_ready("b")
            self.assertEqual(set(m._processes), {"b", "cpu"})
            await m.unload_if_idle()
            self.assertEqual(list(m._processes), ["cpu"])
            await m.ensure_ready("r")
            await m.ensure_ready("b")

    async def test_timeout_and_recovery(self):
        m = self.m
        with (
            patch.object(m, "is_running", AsyncMock(return_value=False)),
            patch("managers.model_manager.launch", return_value=(self.cmd, {})),
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                await m.ensure_ready("l")
        self.assertFalse(m._processes or m._runtime)
        with patch.object(m, "is_running", AsyncMock(side_effect=[False, True])):
            await m.ensure_ready("l")
        proc = m._processes["l"]
        await m.shutdown()
        self.assertIsNotNone(proc.poll())

    async def test_stream_disconnect_and_queued_cancellation(self):
        m = self.m

        async def source():
            yield b": alive\n\n"

        async def send(event):
            if event["type"] == "http.response.body":
                await m.unload_if_idle()
                self.assertTrue(
                    m._request_lock.locked() and m._request_semaphore.locked()
                )
                raise OSError()

        with patch.object(openai, "model_manager", m):
            await m.acquire_request()
            try:
                waiting = asyncio.create_task(openai._admit())
                await asyncio.sleep(0)
                waiting.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiting
                self.assertFalse(m._request_semaphore.locked())
            finally:
                m.release_request()
            await openai._admit()
            from starlette.requests import ClientDisconnect

            with self.assertRaises(ClientDisconnect):
                await openai.ManagedStream(source(), "b", "explicit")(
                    {"type": "http", "asgi": {"spec_version": "2.4"}}, None, send
                )
            self.assertFalse(m._request_lock.locked() or m._request_semaphore.locked())

    async def test_cancel_startup(self):
        m = self.m
        probing = asyncio.Event()

        async def probe_once(name):
            if name in m._processes:
                probing.set()
                await asyncio.Event().wait()
            return False

        with patch.object(m, "is_running", probe_once):
            task = asyncio.create_task(m.ensure_ready("cpu"))
            await asyncio.wait_for(probing.wait(), 2)
            process = m._processes["cpu"]
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNotNone(process.poll())
        self.assertFalse(m._runtime or m._processes)

    def test_video_chat_preserves_sampling_options(self):
        parts = [
            {"type": "text", "text": "Describe this clip"},
            {
                "type": "video_url",
                "video_url": {"url": "data:video/mp4;base64,AAAA"},
                "fps": 2,
                "max_frames": 8,
            },
        ]
        request = ChatCompletionRequest(
            model="b", messages=[{"role": "user", "content": parts}]
        )
        self.assertEqual(request.model_dump()["messages"][0]["content"], parts)

    async def test_discovery_and_missing_pack(self):
        from app import app
        from api import auth

        m = self.m
        self.pack.unlink()
        router = RouterManager({}, m.registry)
        with (
            patch.object(openai, "model_manager", m),
            patch.object(openai, "router_manager", router),
            patch.object(auth, "model_manager", m),
            patch.object(m, "is_running", AsyncMock(return_value=False)) as running,
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                data = (await client.get("/v1/models")).json()["data"]
                self.assertIn("b", [r["id"] for r in data])
                running.assert_not_awaited()
                reply = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "b",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(reply.status_code, 503)
                self.assertIn("missing", reply.json()["error"]["message"])
                self.assertFalse(
                    m._runtime
                    or m._processes
                    or m._request_lock.locked()
                    or m._request_semaphore.locked()
                )

    async def test_external_is_never_stopped(self):
        m = self.m
        with (
            patch.object(m, "is_running", AsyncMock(return_value=True)),
            patch.object(m, "_stop") as stop,
        ):
            await m.ensure_ready("b")
            await m.unload_if_idle()
            await m.shutdown()
            stop.assert_not_called()
