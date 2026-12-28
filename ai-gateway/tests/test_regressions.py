import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from api.auth import authorize

from api.openai import _stream_content

from managers.router_manager import RouterManager
from managers.session_manager import SessionManager


class StreamingTests(unittest.TestCase):
    def test_collects_split_sse_content_and_done_marker(self):
        first = b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
        second = b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n'
        buffer, content, done = _stream_content(first, b"")
        self.assertEqual(content, ["hel"])
        self.assertFalse(done)
        _, content, done = _stream_content(second, buffer)
        self.assertEqual(content, ["lo"])
        self.assertTrue(done)

    def test_authorization_uses_configured_bearer_key(self):
        valid = Request(
            {"type": "http", "headers": [(b"authorization", b"Bearer test-secret")]}
        )
        invalid = Request({"type": "http", "headers": [(b"authorization", b"******")]})
        with patch(
            "api.auth.model_manager.config", {"gateway": {"api_key": "test-secret"}}
        ):
            authorize(valid)
            with self.assertRaises(HTTPException):
                authorize(invalid)


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_summary_survives_multiple_compactions(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = SessionManager(directory, max_recent_messages=2)
            await manager.save(
                "example",
                [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "one"},
                    {"role": "user", "content": "second"},
                ],
            )
            context = await manager.context(
                "example", [{"role": "user", "content": "third"}]
            )
            self.assertIn("first", context[0]["content"])
            await manager.save(
                "example",
                [
                    {"role": "user", "content": "third"},
                    {"role": "assistant", "content": "three"},
                ],
            )
            saved = json.loads(
                (Path(directory) / "example.json").read_text(encoding="utf-8")
            )
            self.assertIn("first", saved["summary"])


class RouterManagerTests(unittest.TestCase):
    def test_resolves_route_aliases_to_registry_models(self):
        registry = type("Registry", (), {"get": lambda self, name: name})()
        manager = RouterManager(
            {"chat": {"model": "chat-model"}, "coder": {"model": "coder-model"}},
            registry,
        )

        self.assertEqual(manager.resolve_model("chat"), "chat-model")
        self.assertEqual(manager.resolve_model("coder-model"), "coder-model")
