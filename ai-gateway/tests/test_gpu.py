import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
from fastapi import HTTPException

from api import openai
from app import app
from managers.gpu import Coordinator, site
from managers.model_manager import ModelManager

TOKEN = "test-only-" * 5
BODY = {"required_mb": 4096, "ttl_seconds": 120}


class LeaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = self.root / "config.yaml"
        config.write_text("""
gateway: {}
models:
  fast: {engine: basalt, endpoint: 'http://localhost:8001/v1', start_command: basalt}
  cpu: {endpoint: 'http://localhost:8002/v1', start_command: host, cpu_only: true}
""")
        self.m = ModelManager(config)
        self.free = self.enterContext(patch("managers.gpu.free_mb", return_value=16000))
        self.a, self.b = ["/v1/gpu/leases/" + str(uuid4()) for _ in range(2)]
        await self.start()

    async def start(self):
        self.m.coordinator = self.c = Coordinator(self.m, self.root, TOKEN)
        self.addCleanup(self.c.close)
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=site(self.c)),
                base_url="http://private",
                headers={"Authorization": "Bearer " + TOKEN},
            )
        )

    async def put(self, path, expected):
        r = await self.client.put(path, json=BODY)
        self.assertEqual(r.status_code, expected)
        self.assertFalse(r.content)

    async def reserve(self, path):
        await self.put(path, 409)
        await self.c.task
        await self.put(path, 204)

    async def test_validation(self):
        for h in ("", "Bearer inference"):
            self.assertEqual(
                (
                    await self.client.put(
                        self.a, headers={"Authorization": h}, json=BODY
                    )
                ).status_code,
                401,
            )
        for body in (
            {},
            dict(BODY, required_mb=True),
            dict(BODY, required_mb=16385),
            dict(BODY, ttl_seconds=0),
        ):
            self.assertEqual(
                (await self.client.put(self.a, json=body)).status_code, 422
            )
        self.assertEqual(
            (await self.client.put(self.a + "x", json=BODY)).status_code, 422
        )
        self.assertIsNone(self.c.job)

    async def test_retry_renew_restart_expiry_stale_release(self):
        await self.reserve(self.a)
        self.c.deadline -= 30
        deadline = self.c.deadline
        await self.put(self.a, 204)
        self.assertGreater(self.c.deadline, deadline)
        self.assertEqual(self.free.await_count, 2)
        await self.put(self.b, 409)
        self.c.close()
        await self.start()
        await self.put(self.b, 409)
        await self.put(self.a, 204)
        with self.assertRaises(HTTPException):
            await self.m.ensure_ready("fast")
        await self.c.guard("cpu")
        self.c.deadline = 0
        self.free.return_value = 500
        with self.assertRaises(HTTPException):
            await self.m.ensure_ready("fast")
        self.free.return_value = 16000
        await self.reserve(self.b)
        self.assertEqual((await self.client.delete(self.a)).status_code, 404)
        await self.put(self.b, 204)
        self.assertEqual((await self.client.delete(self.b)).status_code, 204)
        await self.put(self.a, 409)
        await self.put(self.b, 409)
        await self.c.guard("fast")

    async def test_duplicate_claim_unloads_once_and_checks_free_again(self):
        proc = Mock()
        proc.poll.return_value = None
        self.m._processes["fast"] = proc
        self.free.side_effect = [16000, 1000, 16000]

        def status(loaded):
            return httpx.Response(
                200,
                request=httpx.Request("GET", "http://local"),
                json={"model": "fast", "loaded": loaded},
            )

        with (
            patch.object(
                httpx.AsyncClient, "get", side_effect=[status(True), status(False)]
            ),
            patch.object(
                httpx.AsyncClient, "post", return_value=status(False)
            ) as unload,
        ):
            await self.put(self.a, 409)
            await self.c.task
            await self.put(self.a, 503)
            await self.put(self.a, 204)
            await self.put(self.a, 204)
            unload.assert_awaited_once_with(
                "http://localhost:8001/v1/unload", json={"model": "fast"}
            )
            self.assertEqual(self.m.states["fast"]["state"], "unloaded")

    async def test_token_rotation_cannot_release_previous_owner(self):
        await self.reserve(self.a)
        self.c.close()
        other = Coordinator(self.m, self.root, TOKEN + "rotated")
        self.addCleanup(other.close)
        self.assertEqual(other.release(self.a.split("/")[-1]), 404)
        self.assertEqual(await other.claim(self.a.split("/")[-1], 4096), 409)
        self.assertEqual(await other.claim(self.b.split("/")[-1], 4096), 409)

    async def test_failed_unload(self):
        proc = Mock()
        proc.poll.return_value = None
        self.m._processes["fast"] = proc
        with patch.object(
            httpx.AsyncClient, "get", side_effect=httpx.ConnectError("offline")
        ):
            await self.put(self.a, 409)
            await self.c.task
        await self.put(self.a, 503)
        proc.kill.assert_not_called()
        proc.terminate.assert_not_called()

    async def test_lost_drain_and_competition(self):
        gate = asyncio.Event()

        async def wait():
            await gate.wait()
            return 16000

        self.free.side_effect = wait
        await asyncio.gather(self.put(self.a, 409), self.put(self.b, 409))
        await self.put(self.a, 409)
        gate.set()
        await self.c.task
        self.free.assert_awaited_once()
        self.c.deadline = 0
        self.c.expire()
        self.assertIsNone(self.c.job)

    async def test_stream_then_external_result(self):
        async def stream(*args):
            await self.put(self.a, 409)
            self.assertIsNone(self.c.job)
            yield b"data: [DONE]\n\n"

        with (
            patch.object(openai, "model_manager", self.m),
            patch.object(
                openai,
                "router_manager",
                openai.RouterManager({}, self.m.registry, self.m),
            ),
            patch.object(openai, "authorize"),
            patch.object(openai.client, "stream_text_completion", stream),
            patch.object(
                self.m, "get_endpoint", AsyncMock(return_value="http://local")
            ),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://public"
            ) as public:
                r = await public.post(
                    "/v1/completions",
                    json=dict(model="fast", prompt="test", stream=True),
                )
                self.assertIn("[DONE]", r.text)
                await self.reserve(self.a)
                r = await public.post(
                    "/v1/chat/completions",
                    json=dict(
                        model="fast",
                        messages=[
                            dict(role="tool", tool_call_id="job", content="queued")
                        ],
                    ),
                )
                self.assertEqual(r.status_code, 503)
                self.assertEqual(r.headers["retry-after"], "5")
                self.assertFalse(self.m._request_lock.locked())
                self.assertEqual((await public.get("/health")).status_code, 200)

    async def test_public_surface(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://public"
        ) as public:
            for method, path in [
                ("PUT", self.a),
                ("POST", "/v1/images/generations"),
                ("GET", "/v1/images/a.png"),
                ("POST", "/images/generations"),
                ("POST", "/v1/images/edits"),
            ]:
                self.assertEqual((await public.request(method, path)).status_code, 404)
