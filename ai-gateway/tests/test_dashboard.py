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

from dashboard.config import document, save
from dashboard.control import Control, Profile
from dashboard.library import catalog, source
from dashboard.server import create_site
from managers.model_manager import ModelManager
from managers.router_manager import profiles_config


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
        self.assertEqual(set(self.control.snapshot()["slots"]), {"chat","classifier"})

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
            self.assertTrue(m.registry.get("chat").basalt["model_options"]["fit-max-tokens"])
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

    async def test_rotate_client_key_without_leaking_it(self):
        from fastapi import HTTPException
        from starlette.requests import Request

        from api.auth import authorize
        from dashboard.settings import restore_key

        secret = "stage-super-secret-only-for-testing"
        m = self.manager
        m.config["gateway"]["api_key"] = "initial"
        self.assertEqual(
            (await self.client.put("/api/client-key", content=secret)).status_code, 401
        )
        invalid = await self.client.put(
            "/api/client-key", headers=self.headers, content="short"
        )
        self.assertEqual(invalid.status_code, 409)
        self.assertNotIn("short", invalid.text)
        response = await self.client.put(
            "/api/client-key", headers=self.headers, content=secret
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(secret, response.text)
        state = await self.client.get("/api/state", headers=self.headers)
        self.assertTrue(state.json()["key_rotated"])
        self.assertNotIn(secret, state.text)
        path = self.control.state_dir / "credential.json"
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(secret, path.read_text())
        fresh = ModelManager(self.config)
        restore_key(fresh, self.control.state_dir)
        for manager in (m, fresh):
            with patch("api.auth.model_manager", manager):

                def check(key):
                    authorize(
                        Request(
                            {
                                "type": "http",
                                "headers": [
                                    (b"authorization", ("Bearer " + key).encode())
                                ],
                            }
                        )
                    )

                check(secret)
                with self.assertRaises(HTTPException):
                    check("initial")

    async def test_add_persist_and_remove_id(self):
        name = "new-model"
        path = "/api/models/" + name
        profile = {"path": "folder with space/q.basalt", "persistent": True, "idle": 0}
        self.assertEqual(
            (
                await self.client.post(path, json=profile, headers=self.headers)
            ).status_code,
            201,
        )
        self.assertEqual(self.manager.registry.get(name).engine, "basalt")
        self.manager.last_used[name] = 0
        await self.manager.unload_if_idle()
        self.assertIn(name, self.manager.last_used)
        for bad in (name, "auto", "gateway", "classifier", "chat", "!"):
            self.assertEqual(
                (
                    await self.client.post(
                        "/api/models/" + bad, json=profile, headers=self.headers
                    )
                ).status_code,
                409,
            )
        other = Control(ModelManager(self.config), self.models, self.control.state_dir)
        other.restore()
        self.assertTrue(other.manager.registry.get(name).persistent)
        self.assertTrue(other.snapshot()["slots"][name]["created"])
        self.assertEqual(
            (await self.client.delete(path, headers=self.headers)).status_code, 200
        )
        self.assertTrue(self.pack.exists())
        self.assertNotIn(name, self.manager.registry.names())
        self.assertNotIn(name, self.manager.states)
        self.assertNotIn(name, self.config.read_text())

    async def test_image_settings_safe_fields_and_restore(self):
        from dashboard.settings import ImageSettings

        config = {
            "enabled": True,
            "model": "flux",
            "aliases": ["preview"],
            "steps": 4,
            "sampling_method": "euler",
            "signed_url_secret": "never-include-this",
        }
        self.manager.config["image_generation"] = config
        self.control.images = ImageSettings(self.manager, self.control.state_dir)
        url = "/api/images"
        for invalid in (
            {"steps": 0},
            {"allowed_sizes": ["640x1"]},
            {"sd_cli": "bad"},
            {"sampling_method": "invalid"},
        ):
            r = await self.client.put(url, json=invalid, headers=self.headers)
            self.assertIn(r.status_code, (409, 422))
        self.assertEqual(config["steps"], 4)
        async with self.manager._request_lock:
            task = asyncio.create_task(
                self.client.put(
                    url,
                    headers=self.headers,
                    json={"model":"preview", "steps": 10, "allowed_sizes": ["512x512"], "cpu_only": True, "system_prompt": "Only invoke for original assets"},
                )
            )
            await asyncio.sleep(0.02)
            self.assertFalse(task.done())
        self.assertEqual((await task).status_code, 200)
        self.assertEqual(config["model"],"preview")
        self.assertEqual(config["aliases"],["flux"])
        self.assertEqual(config["steps"], 10)
        from managers.router_manager import settings
        for manager in (self.manager, ModelManager(self.config)):
            self.assertEqual(settings(manager)[1].system_prompt, "Only invoke for original assets")
        self.assertTrue(config["cpu_only"])
        self.assertNotIn(
            "never-include-this",
            (await self.client.get("/api/state", headers=self.headers)).text,
        )
        self.assertEqual(ModelManager(self.config).config["image_generation"]["steps"], 10)
        await self.client.delete(url, headers=self.headers)
        self.assertEqual(config["steps"], 4)
        self.assertEqual(config["model"],"flux")
        self.assertEqual(config["signed_url_secret"], "never-include-this")
        self.assertNotIn("system_prompt",config)

    async def test_auto_compact_persistence(self):
        params = dict(compaction_model_id="remote", execution_model_id="chat", temperature=0.2)
        url = "/api/auto-compact"
        result = await self.client.put(url, json=params, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(ModelManager(self.config).config["auto_compact"]["temperature"], 0.2)
        saved = ModelManager(self.config).config["auto_compact"]
        self.assertEqual((saved["min_prompt_tokens"],saved["min_reduction_percent"],saved["policy"],saved["timeout_seconds"]),(2048,20,"adaptive",60))
        params.update(min_prompt_tokens=0,min_reduction_percent=30,policy="when_loaded")
        result=await self.client.put(url,json=params,headers=self.headers)
        self.assertEqual(result.status_code,200)
        self.assertEqual(ModelManager(self.config).config["auto_compact"]["policy"],"when_loaded")
        params["execution_model_id"] = "auto"
        result = await self.client.put(url, json=params, headers=self.headers)
        self.assertIn(result.status_code, (409, 422))

    async def test_layer_validation_persistence_and_references(self):
        url = "/api/auto-compact"
        params = dict(compaction_model_id="chat", execution_model_id="chat")
        layer = dict(name="Plan", model_id="classifier", system_prompt="Plan", top_k=20)
        for layers in ([layer] * 17, [dict(layer, model_id="auto")],
                       [dict(layer, system_prompt=" ")], [dict(layer, temperature=3)]):
            result = await self.client.put(url, json=dict(params, layers=layers), headers=self.headers)
            self.assertIn(result.status_code, (409, 422))
        result = await self.client.put(url, json=dict(params, layers=[layer] * 16), headers=self.headers)
        self.assertEqual(result.status_code, 200)
        snapshot = self.control.snapshot()
        self.assertEqual(snapshot["max_reasoning_layers"], 16)
        self.assertEqual(len(snapshot["auto_compact"]["layers"]), 16)
        self.assertEqual(snapshot["auto_compact"]["layers"][-1]["top_k"], 20)
        result = await self.client.delete("/api/models/classifier/id", headers=self.headers)
        self.assertIn("auto_compact.layers[Plan]", result.text)
        result = await self.client.post("/api/models/classifier/rename",
                                        json={"name": "planner"}, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        saved = ModelManager(self.config).config["auto_compact"]["layers"][0]
        self.assertEqual(saved["model_id"], "planner")
        self.assertEqual(saved["top_k"], 20)

    async def test_rename_classifier_and_references(self):
        params = dict(compaction_model_id="classifier", execution_model_id="chat")
        await self.client.put("/api/auto-compact", json=params, headers=self.headers)
        path = "/api/models/classifier/rename"
        for bad in ("auto","chat","a/b"):
            result = await self.client.post(path,json={"name":bad},headers=self.headers)
            self.assertEqual(result.status_code,409)
        result=await self.client.post(path,json={"name":"compact"},headers=self.headers)
        self.assertEqual(result.status_code,200)
        for m in (self.manager,ModelManager(self.config)):
            self.assertNotIn("classifier",m.registry.names())
            self.assertEqual(m.config["auto_compact"]["compaction_model_id"],"compact")
            self.assertEqual(m.registry.get("compact").upstream_model,"compact")
        with patch.object(self.manager,"_listening",return_value=False):
            await self.control.apply("compact",Profile(path="folder with space/test.gguf",layers=0))
        self.assertTrue(ModelManager(self.config).config["models"]["compact"]["cpu_only"])

    async def test_external_edits_are_preserved(self):
        self.config.write_text(self.config.read_text()+"\n# external change\n")
        params = dict(compaction_model_id="classifier", execution_model_id="chat")
        response=await self.client.put("/api/auto-compact",json=params,headers=self.headers)
        self.assertEqual(response.status_code,409)
        self.assertTrue(self.config.read_text().endswith("# external change\n"))
        self.assertNotIn("auto_compact",self.manager.config)

    async def test_legacy_profile_migration(self):
        import json
        self.control.path.write_text(json.dumps({"chat":{"path":"folder with space/q.basalt"}}))
        self.control.restore()
        self.assertEqual(ModelManager(self.config).registry.get("chat").engine,"basalt")
        self.control.path.write_text("{}")
        other=Control(ModelManager(self.config),self.models,self.control.state_dir)
        other.restore()
        self.assertTrue(other.snapshot()["slots"]["chat"]["custom"])
        await other.apply("chat",None)
        self.assertEqual(ModelManager(self.config).registry.get("chat").engine,"llama.cpp")

    async def test_delete_yaml_model(self):
        from dashboard.config import document, save
        data = document(self.manager)
        data["routes"] = {"chat": {"model": "chat"}, "other": {"model": "remote"}}
        save(self.manager, data)
        url = "/api/models/chat/id"
        self.assertEqual((await self.client.delete(url)).status_code, 401)
        with patch.object(self.manager, "_listening", return_value=False):
            await self.control.apply("chat", Profile(path="folder with space/test.gguf"))
        result = await self.client.delete(url, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        self.assertTrue(self.gguf.exists())
        self.assertNotIn("chat", self.control.snapshot()["slots"])
        for manager in (self.manager, ModelManager(self.config)):
            self.assertNotIn("chat", manager.registry.names())
            self.assertEqual(manager.config["routes"], {"other": {"model": "remote"}})
            self.assertNotIn("chat", manager.config["dashboard_state"]["originals"])


    async def test_workflow_settings_by_mode(self):
        await self.client.post("/api/profiles", json={"name":"Dev"}, headers=self.headers)
        params = dict(compaction_model_id="chat", execution_model_id="chat",
                      persist_brief=True, review_milestones=True, verify_final=True,
                      milestone_model_id="classifier", verifier_model_id="remote", correction_attempts=2)
        for invalid in (dict(correction_attempts=3),dict(verifier_model_id="missing")):
            r = await self.client.put("/api/auto-compact?profile=Dev", json={**params,**invalid}, headers=self.headers)
            self.assertIn(r.status_code, (409,422))
        r = await self.client.put("/api/auto-compact?profile=Dev", json=params, headers=self.headers)
        self.assertEqual(r.status_code,200)
        self.assertFalse(self.control.snapshot()["auto_compact"]["persist_brief"])
        cfg = ModelManager(self.config).config["auto_compact"]["Dev"]
        for k,v in params.items():
            self.assertEqual(cfg[k],v)

    async def test_profile_clone_and_atomic_creation(self):
        data = document(self.manager)
        data["routes"] = {"image_gen": {"model": "paint"}, "chat": {"model": "chat"}}
        data["auto_compact"] = dict(
            compaction_model_id="classifier", execution_model_id="chat",
            layers=[dict(name=str(i), model_id="chat", system_prompt="Plan") for i in range(5)],
        )
        save(self.manager, data)
        snapshot = self.control.snapshot()
        self.assertEqual(list(snapshot["profiles"]), ["auto"])
        self.assertEqual(snapshot["profiles"]["auto"]["layers"], 5)
        before = self.config.read_bytes()
        for invalid in (dict(name="Dev", display_name="chat"), dict(name="layers")):
            r = await self.client.post("/api/profiles", json=invalid, headers=self.headers)
            self.assertEqual(r.status_code, 409)
            self.assertEqual(self.config.read_bytes(), before)
            self.assertNotIn("Dev", self.control.snapshot()["profiles"])
        r = await self.client.post("/api/profiles", json=dict(name="Dev", display_name="Developer"), headers=self.headers)
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self.control.snapshot()["profiles"]["Dev"]["display_name"], "Developer")
        cfg = (await self.client.get("/api/profiles/Dev", headers=self.headers)).json()
        self.assertEqual(len(cfg["layers"]), 5)
        cfg.update(layers=[], execution_model_id="remote")
        r = await self.client.put("/api/auto-compact?profile=Dev", json=cfg, headers=self.headers)
        self.assertEqual(r.status_code, 200)
        saved = ModelManager(self.config).config["auto_compact"]
        self.assertEqual(len(saved["layers"]), 5)
        self.assertEqual(saved["Dev"]["layers"], [])
        self.assertEqual(saved["Dev"]["execution_model_id"], "remote")
        r = await self.client.put("/api/auto-compact?profile=Deleted", json=cfg, headers=self.headers)
        self.assertEqual(r.status_code, 409)

    async def test_reasoning_profile_crud(self):
        # Create a named profile cloned from the default.
        result = await self.client.post(
            "/api/profiles", json={"name": "Software Engineer"}, headers=self.headers
        )
        self.assertEqual(result.status_code, 201)
        snapshot = self.control.snapshot()
        self.assertIn("Software Engineer", snapshot["profiles"])
        self.assertFalse(snapshot["profiles"]["Software Engineer"]["built_in"])
        self.assertEqual(snapshot["profiles"]["auto"]["built_in"], True)
        # Saved profiles survive a gateway reload.
        saved = ModelManager(self.config).config["auto_compact"]
        self.assertIn("Software Engineer", saved)
        self.assertEqual(saved["Software Engineer"]["execution_model_id"], "chat")
        # Fetch and update the named profile with layers.
        result = await self.client.get(
            "/api/profiles/Software%20Engineer", headers=self.headers
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["execution_model_id"], "chat")
        params = dict(
            compaction_model_id="classifier",
            execution_model_id="chat",
            layers=[dict(name="Plan", model_id="classifier", system_prompt="Plan")],
        )
        result = await self.client.put(
            "/api/auto-compact?profile=Software+Engineer", json=params, headers=self.headers
        )
        self.assertEqual(result.status_code, 200)
        saved = ModelManager(self.config).config["auto_compact"]
        self.assertEqual(len(saved["Software Engineer"]["layers"]), 1)
        # The flat default profile is untouched (no explicit keys were added).
        self.assertNotIn("execution_model_id", saved)
        # Rename updates references and the file.
        result = await self.client.post(
            "/api/profiles/Software Engineer/rename",
            json={"name": "Senior Engineer"},
            headers=self.headers,
        )
        self.assertEqual(result.status_code, 200)
        saved = ModelManager(self.config).config["auto_compact"]
        self.assertNotIn("Software Engineer", saved)
        self.assertIn("Senior Engineer", saved)
        # Display name is stored under dashboard_state.
        result = await self.client.put(
            "/api/profiles/Senior Engineer/display-name",
            json={"display_name": "Software Engineer"},
            headers=self.headers,
        )
        self.assertEqual(result.status_code, 200)
        snapshot = self.control.snapshot()
        self.assertEqual(
            snapshot["profiles"]["Senior Engineer"]["display_name"], "Software Engineer"
        )
        # Deleting removes the profile entirely.
        result = await self.client.delete(
            "/api/profiles/Senior Engineer", headers=self.headers
        )
        self.assertEqual(result.status_code, 200)
        self.assertNotIn(
            "Senior Engineer", self.control.snapshot()["profiles"]
        )
        # Reserved and conflicting names are rejected.
        for bad in ("auto", "gateway", "chat", "classifier", "remote"):
            result = await self.client.post(
                "/api/profiles", json={"name": bad}, headers=self.headers
            )
            self.assertEqual(result.status_code, 409)

    async def test_auto_mode_name_conflicts_with_singular_model_id(self):
        # A singular model ID owns the name: creation, renaming and display
        # names must all refuse it with a clear error.
        result = await self.client.post(
            "/api/profiles", json={"name": "chat"}, headers=self.headers
        )
        self.assertEqual(result.status_code, 409)
        self.assertIn("singular model ID", result.json()["detail"])
        await self.client.post(
            "/api/profiles", json={"name": "Software Engineer"}, headers=self.headers
        )
        # Renaming an existing mode onto a model ID is rejected too.
        result = await self.client.post(
            "/api/profiles/Software Engineer/rename",
            json={"name": "classifier"},
            headers=self.headers,
        )
        self.assertEqual(result.status_code, 409)
        self.assertIn("singular model ID", result.json()["detail"])
        # Display names are client-facing as well and cannot collide.
        result = await self.client.put(
            "/api/profiles/Software Engineer/display-name",
            json={"display_name": "chat"},
            headers=self.headers,
        )
        self.assertEqual(result.status_code, 409)
        self.assertIn("singular model ID", result.json()["detail"])
        # Image runtime IDs are dedicated image-generation routes and never
        # belong in the auto-mode list, so they are refused as mode names too.
        self.manager.config["image_generation"] = {
            "enabled": True,
            "model": "image_gen",
            "aliases": ["gpt-image-1"],
        }
        result = await self.client.post(
            "/api/profiles", json={"name": "image_gen"}, headers=self.headers
        )
        self.assertEqual(result.status_code, 409)
        self.assertIn("image route", result.json()["detail"])
        result = await self.client.post(
            "/api/profiles", json={"name": "gpt-image-1"}, headers=self.headers
        )
        self.assertEqual(result.status_code, 409)
        # A pre-existing profile that shares an image route's name (created
        # before the guard existed) must not render as an editable auto mode.
        data = document(self.manager)
        data.setdefault("auto_compact", {})["image_gen"] = {
            "compaction_model_id": "classifier",
            "execution_model_id": "chat",
            "layers": [],
        }
        save(self.manager, data)
        self.assertIn("image_gen", profiles_config(self.manager))
        self.assertNotIn("image_gen", self.control.snapshot()["profiles"])

    async def test_singular_model_id_cannot_shadow_auto_mode(self):
        # Renaming a singular model ID onto an existing auto-mode name would
        # let clients reach the model directly, bypassing the pipeline. The
        # name is free in the registry, so only the profile guard can stop it.
        await self.client.post(
            "/api/profiles", json={"name": "coder"}, headers=self.headers
        )
        with patch.object(self.manager, "_listening", return_value=False):
            result = await self.client.post(
                "/api/models/classifier/rename",
                json={"name": "coder"},
                headers=self.headers,
            )
        self.assertEqual(result.status_code, 409)
        self.assertIn("auto mode", result.json()["detail"])
        self.assertIn("classifier", self.manager.registry.names())

    async def test_snapshot_profiles_cover_every_auto_mode(self):
        # The snapshot exposes every auto-mode profile so the dashboard can
        # filter out any entry that collides with a singular model ID.
        await self.client.post(
            "/api/profiles", json={"name": "Software Engineer"}, headers=self.headers
        )
        profiles = self.control.snapshot()["profiles"]
        self.assertIn("auto", profiles)
        self.assertIn("Software Engineer", profiles)
        self.assertNotIn("chat", profiles)

    async def test_delete_referenced_id_and_unknown_rejected(self):
        await self.client.put("/api/auto-compact", headers=self.headers,
            json={"compaction_model_id":"classifier","execution_model_id":"chat"})
        before = self.config.read_bytes()
        with patch.object(self.manager, "unload_model", AsyncMock()) as unload:
            for name in ("classifier","chat","remote","unknown"):
                result = await self.client.delete(f"/api/models/{name}/id", headers=self.headers)
                self.assertEqual(result.status_code,409)
                if name in ("classifier","chat"):
                    self.assertIn("auto_compact", result.text)
            unload.assert_not_awaited()
        self.assertEqual(self.config.read_bytes(),before)
