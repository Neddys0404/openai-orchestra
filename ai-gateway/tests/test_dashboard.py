import asyncio
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import yaml

from dashboard.control import Control, Profile
from dashboard.library import catalog, source
from dashboard.server import create_site
from managers.model_manager import ModelManager


class DashboardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        folder = self.models / "folder with space"
        folder.mkdir(parents=True)
        self.gguf = folder / "test.gguf"
        self.gguf.write_bytes(b"GGUF")
        self.pack = folder / "q.basalt"
        self.pack.write_bytes(b"BASALTMF")
        self.config = self.root / "gateway.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "dashboard": {
                        "llama_executable": sys.executable,
                        "basalt_executable": sys.executable,
                    },
                    "models": {
                        "chat": {
                            "endpoint": "http://127.0.0.1:18010/v1",
                            "start_command": [
                                "llama-server",
                                "-m",
                                str(self.gguf),
                                "--jinja",
                                "-c",
                                "1024",
                            ],
                        },
                        "classifier": {
                            "endpoint": "http://localhost:8012/v1",
                            "persistent": True,
                            "start_command": "server",
                        },
                        "remote": {"endpoint": "https://example.org/v1"},
                    },
                }
            )
        )
        self.manager = ModelManager(self.config)
        self.control = Control(self.manager, self.models, self.root / "private")
        self.downloads = self.control.downloads
        self.addAsyncCleanup(self.downloads.close)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_site(self.control, "testkey")),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.client.aclose)
        self.headers = {"Authorization": "Bearer testkey"}
        self.url = (
            "https://huggingface.co/org/repo/blob/main/sub/test.gguf?download=true"
        )

    def test_nested_models_and_shards(self):
        (self.models / "mmproj-F16.gguf").touch()
        (self.models / "outside.gguf").symlink_to(self.config)
        (self.models / "file-00001-of-00002.gguf").touch()
        self.assertEqual(len(catalog(self.models)), 2)
        (self.models / "file-00002-of-00002.gguf").touch()
        rows = catalog(self.models)
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum(f["parts"] for f in rows), 4)
        self.assertEqual(set(self.control.snapshot()["slots"]), {"chat"})

    async def test_access_control(self):
        for path, method in [
            ("state", "GET"),
            ("downloads", "POST"),
            ("models/chat", "PUT"),
            ("models/chat", "DELETE"),
        ]:
            self.assertEqual(
                (await self.client.request(method, "/api/" + path)).status_code, 401
            )
        response = await self.client.get("/api/state", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("testkey", response.text)
        self.assertNotIn("start_command", response.text)
        for profile in [
            {"path": "../secret.gguf"},
            {"path": "x", "extra_args": ["--port"]},
            {"path": "x", "context": -1},
        ]:
            response = await self.client.put(
                "/api/models/chat", headers=self.headers, json={"profile": profile}
            )
            self.assertIn(response.status_code, (409, 422))

    async def test_profile_lock_restore_and_rollback(self):
        m = self.manager
        original = m.models["chat"]
        profile = Profile(
            path="folder with space/q.basalt", context=2048, temperature=0
        )
        with patch.object(m, "_listening", return_value=False):
            async with m._request_lock:
                task = asyncio.create_task(self.control.apply("chat", profile))
                await asyncio.sleep(0.01)
                self.assertFalse(task.done())
            await task
            self.assertEqual(m.registry.get("chat").basalt["max_context"], 2048)
            self.assertEqual(m.registry.get("chat").prepare({})["temperature"], 0)
            other = Control(
                ModelManager(self.config), self.models, self.root / "private"
            )
            other.restore()
            self.assertEqual(other.manager.models["chat"], m.models["chat"])
            llama = Profile(path="folder with space/test.gguf", layers=12)
            with patch.object(
                m,
                "ensure_ready",
                AsyncMock(side_effect=RuntimeError("startup failure")),
            ):
                with self.assertRaises(RuntimeError):
                    await self.control.apply("chat", llama, True)
            self.assertEqual(m.models["chat"].engine, "basalt")
            await self.control.apply("chat", llama)
            argv = m.models["chat"].start_command
            self.assertIn("--jinja", argv)
            self.assertIn(str(self.gguf), argv)
            self.assertEqual(argv[argv.index("-ngl") + 1], "12")
            await self.control.apply("chat", None)
            self.assertEqual(m.models["chat"], original)

    def test_invalid_sources(self):
        for link in [
            "http://huggingface.co/o/m/blob/main/x.gguf",
            "https://evil.example/o/m/blob/main/x.gguf",
            "https://huggingface.co/o/m/resolve/%2e%2e/a.gguf",
            self.url.replace(".gguf", ".py"),
        ]:
            with self.assertRaises(ValueError):
                source(link)

    async def test_transfers_outlive_http_request(self):
        gate = asyncio.Event()

        async def transfer(client, url, dest, job):
            await gate.wait()
            dest.write_bytes(b"GGUF")

        with patch.object(self.downloads, "transfer", transfer):
            response = await self.client.post(
                "/api/downloads", headers=self.headers, json={"url": self.url}
            )
            self.assertEqual(response.status_code, 202)
            job = response.json()["name"]
            await self.client.aclose()
            self.assertIn(job, self.downloads.tasks)
            with self.assertRaises(ValueError):
                self.downloads.queue(self.url)
            gate.set()
            await self.downloads.tasks[job]
            self.assertEqual(self.downloads.jobs[job]["status"], "Complete")

    async def test_safe_redirect_and_atomic_install(self):
        content = b"GGUFdata"

        def handler(request):
            if request.url.host == "huggingface.co":
                self.assertEqual(request.headers["Authorization"], "Bearer private")
                return httpx.Response(
                    302,
                    headers={
                        "location": "https://cdn-lfs.hf.co/file",
                        "x-linked-etag": hashlib.sha256(content).hexdigest(),
                    },
                )
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, content=content)

        dest = self.models / "download.gguf"
        with patch.dict(os.environ, {"HF_TOKEN": "private"}):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                await self.downloads.transfer(client, self.url, dest, {"received": 0})
                self.assertEqual(dest.read_bytes(), content)
                with self.assertRaises(FileExistsError):
                    await self.downloads.transfer(
                        client, self.url, dest, {"received": 0}
                    )
                self.assertFalse(list(self.models.glob("*.part")))

    async def test_redirect_and_header_rejection(self):
        dest = self.models / "download.gguf"
        for response in [
            httpx.Response(302, headers={"location": "http://localhost/a"}),
            httpx.Response(200, content=b"html"),
        ]:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda request: response)
            ) as client:
                with self.assertRaises(ValueError):
                    await self.downloads.transfer(
                        client, self.url, dest, {"received": 0}
                    )
                self.assertFalse(dest.exists())
                self.assertFalse(list(self.models.glob("*.part")))
