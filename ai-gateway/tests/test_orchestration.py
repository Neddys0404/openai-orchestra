import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from api import auth, openai
from app import app
from llm.orchestration import intent
from managers.model_manager import model_manager
from managers.router_manager import RouterManager
from models.registry import ModelRegistry


def answer(content, **kwargs):
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content, **kwargs},
                "finish_reason": "stop",
            }
        ]
    }


def call(**args):
    return {
        "id": "image1",
        "type": "function",
        "function": {"name": "generate_image", "arguments": json.dumps(args)},
    }


BLOCK = '<generate_image>{"prompt":"lighthouse"}</generate_image>'
URL = "https://gateway.test/signed.png"


class ChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.auto = dict(
            compaction_model_id="small", execution_model_id="big", min_prompt_tokens=3
        )
        self.images = dict(enabled=True, model="paint")
        models = {k: {"endpoint": "http://local"} for k in ("small", "big")}
        self.config = dict(
            models=models, image_generation=self.images, auto_compact=self.auto
        )
        registry = ModelRegistry(models)
        self.infer = AsyncMock(return_value=answer("ok"))
        self.paint = AsyncMock(return_value=SimpleNamespace(url=URL))
        self.endpoint = AsyncMock(return_value="http://local")
        for obj, key, value in [
            (auth, "authorize", lambda _: None),
            (openai, "authorize", lambda _: None),
            (openai, "router_manager", RouterManager({}, registry)),
            (model_manager, "config", self.config),
            (model_manager, "registry", registry),
            (model_manager, "get_endpoint", self.endpoint),
            (model_manager, "_request_lock", asyncio.Lock()),
            (openai.client, "completion", self.infer),
        ]:
            self.enterContext(patch.object(obj, key, value))
        self.enterContext(patch("llm.orchestration.generate_image", self.paint))
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def post(self, text, model="big", headers=None, **kwargs):
        body = dict(messages=[dict(role="user", content=text)], model=model)
        r = await self.client.post(
            "/v1/chat/completions", json={**body, **kwargs}, headers=headers
        )
        self.assertFalse(model_manager._request_lock.locked())
        return r

    @property
    def body(self):
        return self.infer.await_args.args[1]

    async def test_auto(self):
        self.images["enabled"] = False
        self.infer.side_effect = [answer("Test alpha"), answer("ok")]
        messages = [
            dict(role="developer", content="keep"),
            dict(
                role="user",
                content=[
                    dict(type="text", text="Please please test alpha"),
                    dict(type="file", file={"file_id": "x"}),
                ],
            ),
        ]
        r = await self.post(
            "",
            model="auto",
            messages=messages,
            temperature=0.7,
            tools=[{"type": "function"}],
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.body["model"], "big")
        self.assertEqual(self.body["temperature"], 0.7)
        messages[-1]["content"][0]["text"] = "Test alpha"
        self.assertEqual(self.body["messages"], messages)
        self.assertNotIn("tools", self.infer.await_args_list[0].args[1])

    async def test_short(self):
        await self.post("hi", "gateway")
        self.assertEqual(self.infer.await_count, 1)
        self.assertEqual(self.body["model"], "big")

    async def test_fallback(self):
        for bad in (
            RuntimeError(),
            TimeoutError(),
            answer(""),
            answer("x" * 80),
            answer("lose numbers"),
        ):
            self.infer.side_effect = [bad, answer("ok")]
            original = "Do not omit 123"
            await self.post(original, "auto")
            self.assertEqual(self.body["messages"][-1]["content"], original)
        self.auto.update(compaction_model_id="auto", fallback_to_original=False)
        self.assertEqual((await self.post(original, "auto")).status_code, 502)

    async def test_same(self):
        self.auto.update(compaction_model_id="big")
        await self.post("a very long question", "auto")
        self.assertEqual(
            [x.args[0] for x in self.endpoint.await_args_list], ["big", "big"]
        )

    async def test_no_generation(self):
        for text in (
            "Explain how image generation works",
            "Generate an image prompt",
            "Describe this attached image",
            BLOCK,
            "Do not generate an image",
        ):
            await self.post(text)
            self.assertNotIn("tools", self.body)
        self.images["universal"] = False
        await self.post("Draw a castle")
        self.assertEqual(
            self.body["messages"], [dict(role="user", content="Draw a castle")]
        )
        self.paint.assert_not_awaited()

    async def test_direct(self):
        for model, text in [
            ("auto", "Create a pixel-art medieval village"),
            ("big", "Draw a medieval castle"),
            ("small", "Create a logo for my company"),
        ]:
            r = await self.post(text, model)
            self.assertIn(URL, r.text)
        self.assertEqual(self.paint.await_count, 3)
        self.infer.assert_not_awaited()

    async def test_retry(self):
        for _ in range(2):
            await self.post(
                "Generate a texture for my game", headers={"Idempotency-Key": "once"}
            )
        self.paint.assert_awaited_once()

    async def test_mixed(self):
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="hero")]),
            answer("<html>site</html>"),
        ]
        external = {"type": "function", "function": {"name": "weather"}}
        r = await self.post(
            "Build a website and generate a hero image", tools=[external]
        )
        self.assertIn(URL, r.text)
        self.assertIn("site", r.text)
        self.assertEqual(self.body["tools"], [external])
        self.assertTrue(any(m["role"] == "tool" for m in self.body["messages"]))
        self.paint.assert_awaited_once()

    async def test_stream(self):
        self.config["models"]["big"]["supports_tools"] = False
        self.infer.side_effect = [answer("page" + BLOCK), answer("done")]
        r = await self.post("Build a website", stream=True)
        self.assertNotIn("generate_image", r.text)
        self.assertIn(URL, r.text)
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        self.assertEqual(r.text.count("[DONE]"), 1)
        self.paint.assert_awaited_once()

    async def test_malformed(self):
        self.images.update(invocation_mode="structured")
        for text in (
            "<generate_image>{",
            "<generate_image>bad</generate_image>",
            BLOCK.replace('{"prompt"', '{"count":-1,"prompt"'),
        ):
            self.infer.side_effect = [answer(text), answer("remaining text")]
            r = await self.post("Make a website")
            self.assertIn("failed", r.text)
            self.assertNotIn("<generate_image", r.text)
        self.paint.assert_not_awaited()

    async def test_failure(self):
        self.paint.side_effect = HTTPException(502, "generation failed")
        self.assertEqual((await self.post("Draw a forest")).status_code, 502)
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="hero")]),
            answer("other work"),
        ]
        r = await self.post("Build a website")
        self.assertIn("failed", r.text)
        self.assertIn("other work", r.text)

    async def test_concurrent(self):
        requests = [
            self.client.post(
                "/v1/chat/completions",
                json=dict(model="big", messages=[dict(role="user", content=t)]),
            )
            for t in ("Draw a fox", "hello", "Draw a cat")
        ]
        replies = await asyncio.wait_for(asyncio.gather(*requests), 2)
        self.assertEqual([r.status_code for r in replies], [200] * 3)

    def test_intent(self):
        self.assertEqual(intent("Generate HTML containing an image"), "mixed")
        self.assertEqual(intent("Generate an image of a dragon"), "direct")

    async def test_cancellation_releases_request(self):
        for mock, text in [
            (self.infer, "Please compact this prompt"),
            (self.paint, "Draw a fox"),
        ]:
            started = asyncio.Event()

            async def block(*args, **kwargs):
                started.set()
                await asyncio.Event().wait()

            mock.side_effect = block
            task = asyncio.create_task(self.post(text, "auto"))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(model_manager._request_lock.locked())
            mock.side_effect = None

    async def test_detection_only_for_candidates(self):
        self.images.update(detection_model_id="small")
        await self.post("hello")
        self.infer.assert_awaited_once()
        self.infer.return_value = answer("IMAGE")
        await self.post("A portrait of a lighthouse please")
        self.assertEqual(self.body["model"], "small")
        self.paint.assert_awaited_once()

    async def test_client_owned_tool(self):
        external = {"type": "function", "function": {"name": "generate_image"}}
        self.infer.return_value = answer(None, tool_calls=[call(prompt="hero")])
        r = await self.post("Draw a fox", tools=[external])
        self.assertEqual(self.body["tools"], [external])
        self.assertIn("tool_calls", r.text)
        self.paint.assert_not_awaited()

    async def test_limit_and_recursion(self):
        self.infer.return_value = answer(None, tool_calls=[call(prompt="lighthouse")])
        r = await self.post("Build a website", stream=True)
        self.assertIn(URL, r.text)
        self.assertNotIn("generate_image", r.text)
        self.paint.assert_awaited_once()
        self.assertEqual(self.infer.await_count, 2)

    async def test_invalid_native_size(self):
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="test", width=32, height=9999)]),
            answer("text"),
        ]
        r = await self.post("Build a website")
        self.assertIn("failed", r.text)
        self.paint.assert_not_awaited()

    async def test_auto_disabled(self):
        self.auto["enabled"] = False
        await self.post("Implement a long program", "auto")
        self.infer.assert_awaited_once()
        self.assertEqual(self.body["model"], "big")

    async def test_legacy_yaml(self):
        self.config.pop("auto_compact")
        self.config["gateway"] = {"classifier_model": "small"}
        self.config["routes"] = {"chat": {"model": "big"}}
        self.infer.side_effect = [answer("Test alpha"), answer("result")]
        await self.post("Please " * 160 + "test alpha", "auto")
        self.assertEqual(
            [x.args[1]["model"] for x in self.infer.await_args_list], ["small", "big"]
        )
        self.assertEqual(self.body["messages"][-1]["content"], "Test alpha")
