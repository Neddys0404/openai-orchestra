import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from api import auth, openai
from app import app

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
            compaction_model_id="small",
            execution_model_id="big",
            min_prompt_tokens=3,
            policy="always",
        )
        import tempfile, sys

        self.images = dict(
            enabled=True,
            model="paint",
            sd_cli=sys.executable,
            vae=__file__,
            llm=__file__,
            diffusion_model=__file__,
            output_directory=self.enterContext(tempfile.TemporaryDirectory()),
        )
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
            self.assertIn("tools", self.body)
        self.images["universal"] = False
        await self.post("Draw a castle")
        self.assertEqual(
            self.body["messages"], [dict(role="user", content="Draw a castle")]
        )
        self.paint.assert_not_awaited()

    async def test_direct(self):
        self.auto["min_prompt_tokens"] = 2048
        self.infer.side_effect = lambda *_: answer(
            None, tool_calls=[call(prompt="art")]
        )
        for model, text in [
            ("auto", "Create a pixel-art medieval village"),
            ("big", "Draw a medieval castle"),
            ("small", "Create a logo for my company"),
        ]:
            r = await self.post(text, model)
            self.assertIn(URL, r.text)
        self.assertEqual(self.paint.await_count, 3)
        self.assertEqual(self.infer.await_count, 3)

    async def test_retry(self):
        self.infer.side_effect = lambda *_: answer(
            None, tool_calls=[call(prompt="art")]
        )
        for _ in range(2):
            await self.post(
                "Generate a texture for my game", headers={"Idempotency-Key": "once"}
            )
        self.paint.assert_awaited_once()

    async def test_mixed(self):
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="hero", continue_text=True)]),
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
        self.infer.side_effect = [answer(BLOCK), answer("done")]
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
            self.assertTrue("failed" in r.text or r.status_code == 502)
            self.assertNotIn("<generate_image", r.text)
        self.paint.assert_not_awaited()

    async def test_failure(self):
        self.paint.side_effect = HTTPException(502, "generation failed")
        self.assertEqual((await self.post("Draw a forest", "paint")).status_code, 502)
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="hero", continue_text=True)]),
            answer("other work"),
        ]
        r = await self.post("Build a website")
        self.assertIn("failed", r.text)
        self.assertNotIn("other work", r.text)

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

    async def test_cancellation_releases_request(self):
        for mock, text in [
            (self.infer, "Please compact this prompt"),
            (self.paint, "Draw a fox"),
        ]:
            started = asyncio.Event()

            async def block(*args, **kwargs):
                started.set()
                await asyncio.Event().wait()

            self.infer.return_value = answer(None, tool_calls=[call(prompt="fox")])
            mock.side_effect = block
            task = asyncio.create_task(self.post(text, "auto"))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(model_manager._request_lock.locked())
            mock.side_effect = None

    async def test_client_owned_tool(self):
        external = {"type": "function", "function": {"name": "generate_image"}}
        self.infer.return_value = answer(
            None, tool_calls=[call(prompt="hero", continue_text=True)]
        )
        r = await self.post("Draw a fox", tools=[external])
        self.assertEqual(self.body["tools"], [external])
        self.assertIn("tool_calls", r.text)
        self.paint.assert_not_awaited()

    async def test_limit_and_recursion(self):
        self.infer.return_value = answer(
            None, tool_calls=[call(prompt="lighthouse", continue_text=True)]
        )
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
        await self.post("Please " * 160 + "test alpha", "auto")
        self.infer.assert_awaited_once()
        self.assertEqual(self.body["model"], "big")

    async def test_text_only(self):
        for text in (
            "Write me a prompt for FLUX.2.",
            "Explain how image generation works.",
            "Write Python code that generates an image.",
            "What is the difference between FLUX and Stable Diffusion?",
        ):
            with self.subTest(text=text):
                r = await self.post(text)
                self.assertEqual(r.status_code, 200)
                self.assertIn("tools", self.body)
                self.assertEqual(self.body["messages"][-1]["content"], text)
        self.paint.assert_not_awaited()

    async def test_invocation_without_detection(self):
        self.images.update(system_prompt="Image helper instructions")
        self.infer.return_value = answer(None, tool_calls=[call(prompt="Blue towers")])
        r = await self.post("Generate an image of a futuristic city.", stream=True)
        self.assertIn(URL, r.text)
        self.assertNotIn("generate_image", r.text)
        self.infer.assert_awaited_once()
        self.assertIn(self.images["system_prompt"], self.body["messages"][0]["content"])
        self.assertEqual(self.body["tools"][-1]["function"]["name"], "generate_image")
        self.paint.assert_awaited_once()

    async def test_mixed_explanation(self):
        self.images["system_prompt"] = "Custom invocation prompt"
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="Green glass", continue_text=True)]),
            answer("Green glass reflects the canopy."),
        ]
        r = await self.post("Generate a reference image and explain the design.")
        self.assertIn(URL, r.text)
        self.assertIn("canopy", r.text)
        self.assertNotIn(self.images["system_prompt"], str(self.body))
        self.paint.assert_awaited_once()

    async def test_quoted_blocks_are_inert(self):
        self.images.update(invocation_mode="structured")
        for text in [
            '"' + BLOCK + '"',
            "```xml\n" + BLOCK + "\n```",
            "> " + BLOCK,
            "An example follows.\n" + BLOCK,
        ]:
            self.infer.return_value = answer(text)
            r = await self.post("Help with my task", stream=True)
            self.assertNotIn("generate_image", r.text)
            self.assertNotIn("lighthouse", r.text)
        self.paint.assert_not_awaited()
        self.assertEqual(self.infer.await_count, 4)

    async def test_history_and_hot_update(self):
        self.images.update(system_prompt="Invoke for artwork")
        messages = [
            dict(role="system", content="Keep the original"),
            dict(role="developer", content="Preserve colors"),
            dict(role="user", content="A purple ship"),
            dict(role="assistant", content="OK"),
            dict(role="user", content="Draw it."),
        ]
        for prompt in ("Invoke for artwork", "New invocation instructions"):
            self.images["system_prompt"] = prompt
            await self.post("", messages=messages)
            self.assertEqual(self.body["messages"][1:], messages[1:])
            self.assertIn("Keep the original", self.body["messages"][0]["content"])
            self.assertEqual(str(self.body).count(prompt), 1)
        self.assertEqual(self.infer.await_count, 2)
        self.assertNotIn("Invoke for artwork", str(self.body))

    async def test_adapter_boundaries(self):
        from llm.client import UpstreamClient
        from api import images
        from tools.image_tools import ImageGenerator
        from pathlib import Path
        import tempfile

        self.auto.update(system_prompt="Compact instructions only")
        self.images.update(
            system_prompt="Invocation instructions only",
            debug_logging=True,
        )
        text = "A detailed reference image of a purple ship"
        compact = "Reference image of a purple ship"
        for engine in ("basalt", "llama.cpp", "remote"):
            self.config["models"]["big"].update(
                engine=engine, upstream_model="answer-model"
            )
            registry = ModelRegistry(self.config["models"])
            outgoing = []
            replies = iter(
                [
                    answer(compact),
                    answer(
                        None,
                        tool_calls=[
                            call(
                                prompt="Purple ship, side view",
                                seed=17,
                                continue_text=True,
                            )
                        ],
                    ),
                    answer("Here it is"),
                ]
            )

            def handle(request):
                outgoing.append(json.loads(request.content))
                return httpx.Response(200, json=next(replies))

            transport = httpx.MockTransport(handle)
            original_client = httpx.AsyncClient

            def local(**kwargs):
                return original_client(transport=transport, **kwargs)

            with tempfile.TemporaryDirectory() as folder:
                cfg = {
                    **self.images,
                    "output_directory": folder,
                    **{
                        k: __file__ for k in ("sd_cli", "diffusion_model", "llm", "vae")
                    },
                }

                async def run(*args, **kwargs):
                    import zlib, struct

                    def chunk(kind, data):
                        return (
                            struct.pack(">I", len(data))
                            + kind
                            + data
                            + struct.pack(">I", zlib.crc32(kind + data))
                        )

                    header = struct.pack(">IIBBBBB", 1024, 1024, 8, 0, 0, 0, 0)
                    Path(args[args.index("-o") + 1]).write_bytes(
                        bytes.fromhex("89504e470d0a1a0a")
                        + chunk(b"IHDR", header)
                        + chunk(b"IDAT", zlib.compress(bytes(1025 * 1024)))
                        + chunk(b"IEND", b"")
                    )
                    return SimpleNamespace(wait=AsyncMock(), returncode=0)

                with (
                    patch.object(openai, "client", UpstreamClient(registry)),
                    patch.object(model_manager, "registry", registry),
                    patch("llm.client.httpx.AsyncClient", side_effect=local),
                    patch("llm.orchestration.generate_image", images.generate_image),
                    patch.object(images, "image_config", cfg),
                    patch.object(images, "image_generator", ImageGenerator(cfg)),
                    patch.object(images, "_image_url", return_value=URL),
                    patch.object(
                        model_manager,
                        "release_models_for_image_generation",
                        AsyncMock(),
                    ),
                    patch(
                        "api.images.asyncio.create_subprocess_exec", side_effect=run
                    ) as process,
                ):
                    r = await self.post(text, model="auto")
                    self.assertIn(URL, r.text)
                    self.assertEqual(
                        [q["model"] for q in outgoing],
                        ["small", "answer-model", "answer-model"],
                    )
                    compactor, chat, resume = outgoing
                    self.assertEqual(
                        compactor["messages"][0]["content"], self.auto["system_prompt"]
                    )
                    for stage in (compactor, resume):
                        self.assertNotIn(self.images["system_prompt"], str(stage))
                        self.assertNotIn("tools", stage)
                    self.assertEqual(chat["messages"][-1]["content"], compact)
                    self.assertEqual(str(chat).count(self.images["system_prompt"]), 1)
                    self.assertEqual(
                        chat["tools"][0]["function"]["name"], "generate_image"
                    )
                    argv = process.await_args.args
                    self.assertEqual(
                        argv[argv.index("-p") + 1], "Purple ship, side view"
                    )
                    self.assertEqual(argv[argv.index("--seed") + 1], "17")
                    self.assertEqual(
                        process.await_args.kwargs["stdout"], asyncio.subprocess.DEVNULL
                    )
                    for forbidden in (
                        text,
                        compact,
                        self.images["system_prompt"],
                        self.auto["system_prompt"],
                        "generate_image",
                    ):
                        self.assertNotIn(forbidden, str(argv))

    async def test_visual_compaction_falls_back_if_request_disappears(self):
        text = "Please build a page and generate a purple hero image"
        self.infer.side_effect = [answer("Build a page"), answer("ok")]
        await self.post(text, model="auto")
        self.assertEqual(self.body["messages"][-1]["content"], text)
        self.assertEqual(self.body["tools"][-1]["function"]["name"], "generate_image")

    async def test_automatic_structured_retry(self):
        request = httpx.Request("POST", "http://local")
        rejection = httpx.HTTPStatusError(
            "tools unsupported",
            request=request,
            response=httpx.Response(400, request=request),
        )
        self.images.update(system_prompt="Custom image invocation instructions")
        self.infer.side_effect = [rejection, answer(BLOCK)]
        r = await self.post("Draw a tower")
        self.assertIn(URL, r.text)
        self.assertNotIn("tools", self.body)
        self.assertEqual(str(self.body).count(self.images["system_prompt"]), 1)
        self.assertIn("<generate_image>", self.body["messages"][0]["content"])
        self.paint.assert_awaited_once()

    async def test_threshold_and_history(self):
        self.auto.update(min_prompt_tokens=2048, policy="always")
        await self.post("one " * 681, "auto")
        self.endpoint.assert_awaited_once_with("big")
        self.assertEqual(self.body["messages"][-1]["content"], "one " * 681)
        self.infer.side_effect = [answer("test"), answer("ok")]
        turns = [
            dict(role="user", content="old " * 2100),
            dict(role="assistant", content="ok"),
            dict(role="user", content="please please test"),
        ]
        await self.post("", "auto", messages=turns)
        self.assertEqual(self.body["messages"][-3:-1], turns[:-1])
        self.assertEqual(self.body["messages"][-1]["content"], "test")
        self.assertEqual(
            self.infer.await_args_list[-2].args[1]["messages"][-1], turns[-1]
        )

    async def test_zero_threshold_ratio_and_timeout(self):
        self.auto.update(min_prompt_tokens=0, min_reduction_percent=80)
        self.infer.side_effect = [answer("one two"), answer("ok")]
        await self.post("one two three", "auto")
        self.assertEqual(self.body["messages"][-1]["content"], "one two three")
        self.auto.update(timeout_seconds=0.01)

        async def slow(name):
            if name == "small":
                await asyncio.sleep(0.5)
            return "http://test"

        self.endpoint.side_effect = slow
        self.infer.side_effect = None
        await self.post("hey", "auto")
        self.assertEqual(self.body["messages"][-1]["content"], "hey")

    async def test_when_loaded_never_starts(self):
        self.auto.update(policy="when_loaded")
        with patch.object(
            model_manager, "is_running", AsyncMock(side_effect=[False, True])
        ):
            await self.post("one two three", "auto")
            self.infer.assert_awaited_once()
            self.infer.side_effect = [answer("one"), answer("ok")]
            await self.post("one two three", "auto")
            self.assertEqual(self.body["messages"][-1]["content"], "one")
            self.assertEqual(
                [c.args[0] for c in self.endpoint.await_args_list], ["big", "big"]
            )

    async def test_adaptive_cost(self):
        self.auto.update(policy="adaptive")
        with patch.object(
            model_manager,
            "states",
            {"small": {"state": "unloaded"}, "big": {"state": "ready"}},
        ) as states:
            await self.post("one " * 3000, "auto")
            self.endpoint.assert_awaited_once_with("big")
            states["small"].update(state="ready", compact_tps=1000, compact_ratio=0.6)
            states["big"].update(prefill_tps=100)
            self.infer.side_effect = [answer("one"), answer("ok")]
            await self.post("one " * 3000, "auto")
            self.assertEqual(self.body["messages"][-1]["content"], "one")

    async def test_dedicated_id(self):
        self.images["aliases"] = ["picture"]
        for name in ("paint", "picture"):
            r = await self.post("A mountain", name)
            self.assertIn(URL, r.text)
        self.infer.assert_not_awaited()
        self.assertEqual(self.paint.await_count, 2)

    async def test_tool_followup(self):
        turns = [
            dict(role="user", content="Build a site and generate an image"),
            dict(role="assistant", content=None, tool_calls=[{"id": "x"}]),
            dict(role="tool", tool_call_id="x", content="ready"),
        ]
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="site", continue_text=True)]),
            answer("Done"),
        ]
        r = await self.post("", "auto", messages=turns, stream=True)
        self.assertIn(URL, r.text)
        self.assertNotIn("generate_image", r.text)
        self.assertEqual(
            self.infer.await_args_list[0].args[1]["tools"][-1]["function"]["name"],
            "generate_image",
        )
        self.paint.assert_awaited_once()

    async def test_bad_batch(self):
        self.images["max_images"] = 2
        for calls in [
            [call(prompt="one"), call(prompt="two")],
            [call(prompt="one", shell="ls")],
            [call(prompt="one", count=3)],
            [call(prompt="one")],
        ]:
            if (
                len(calls) == 1
                and len(json.loads(calls[0]["function"]["arguments"])) == 1
            ):
                calls[0]["function"]["arguments"] = "{"
            self.infer.return_value = answer(None, tool_calls=calls)
            self.assertIn("failed", (await self.post("draw")).text)
        self.paint.assert_not_awaited()

    async def test_external_and_internal(self):
        other = dict(
            id="x", type="function", function=dict(name="weather", arguments="{}")
        )
        self.infer.return_value = answer(None, tool_calls=[other, call(prompt="sky")])
        r = await self.post(
            "forecast", tools=[dict(type="function", function=dict(name="weather"))]
        )
        self.assertEqual(r.json()["choices"][0]["message"]["tool_calls"], [other])
        self.assertIn(URL, r.text)
        self.paint.assert_awaited_once()

    async def test_fragmented_turn(self):
        from llm.client import collect_turn

        async def chunks(done):
            for name, args in [("generate_", '{"prompt":'), ("image", '"panel"}')]:
                delta = dict(
                    tool_calls=[
                        dict(index=0, id="a", function=dict(name=name, arguments=args))
                    ]
                )
                yield b"data: " + json.dumps(dict(choices=[dict(delta=delta)])).encode()
            if done:
                yield b'data: {"choices":[{"finish_reason":"tool_calls"}]}'
                yield b"data: [DONE]"

        with self.assertRaises(ValueError):
            await collect_turn(chunks(False))
        self.infer.return_value = await collect_turn(chunks(True))
        r = await self.post(
            "Generate a photorealistic product concept image of an industrial controller",
            stream=True,
        )
        self.assertIn(URL, r.text)
        self.paint.assert_awaited_once()
        self.assertEqual(self.paint.await_args.args[0], "panel")

    async def test_reasoning_and_plain_json(self):
        self.infer.return_value = answer('{"prompt":"sky"}', reasoning_content=BLOCK)
        for mode in ("native", "structured"):
            self.images["invocation_mode"] = mode
            await self.post("Explain how FreeRTOS task scheduling works on an ESP32.")
        self.paint.assert_not_awaited()

    async def test_constraints_and_unavailable(self):
        for choice in (
            "none",
            "required",
            dict(type="function", function=dict(name="external")),
        ):
            await self.post("draw", tool_choice=choice)
            self.assertNotIn("tools", self.body)
            self.assertEqual(self.body["tool_choice"], choice)
        with patch("tools.internal.available", return_value=False):
            await self.post("draw")
            self.assertNotIn("tools", self.body)
            self.assertEqual(len(self.body["messages"]), 1)

    async def test_batch_and_unsupported(self):
        self.images.update(max_images=2)
        self.infer.return_value = answer(
            None,
            tool_calls=[call(prompt="front"), {**call(prompt="back"), "id": "second"}],
        )
        await self.post("draw both")
        self.assertEqual(self.paint.await_count, 2)
        self.config["models"]["big"]["supports_tools"] = False
        self.images.update(invocation_mode="native")
        await self.post("test")
        self.assertNotIn("tools", self.body)
        self.assertEqual(len(self.body["messages"]), 1)

    def test_invalid_backend_and_output(self):
        from tools.internal import available
        from tools.image_tools import validate_png
        from pathlib import Path

        self.assertFalse(available({"enabled": True, "model": "missing"}))
        with self.assertRaises(RuntimeError):
            validate_png(Path(__file__), "1024x1024")
