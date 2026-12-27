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
        from pathlib import Path

        self.png = Path(self.images["output_directory"]) / "sample.png"
        self.png.write_bytes(b"test-image")
        self.paint = AsyncMock(return_value=SimpleNamespace(url=URL, path=self.png))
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

    async def test_workflow_brief_survives_two_tool_returns(self):
        self.images["enabled"] = False
        self.auto.update(
            enabled=False,
            persist_brief=True,
            layers=[dict(name="Review", model_id="small", system_prompt="review")],
        )

        def pending(uid):
            return answer(
                None,
                tool_calls=[
                    dict(
                        id=uid,
                        type="function",
                        function=dict(name="read", arguments="{}"),
                    )
                ],
            )

        self.infer.side_effect = [
            answer("check totals"),
            pending("first"),
            pending("second"),
            answer("done"),
            answer("other"),
        ]
        messages = [dict(role="user", content="build")]
        first = await self.post("", model="auto", messages=messages)
        messages.extend(
            [
                first.json()["choices"][0]["message"],
                dict(role="tool", content="42", tool_call_id="first"),
            ]
        )
        second = await self.post("", model="auto", messages=messages)
        self.assertIn("check totals", str(self.body))
        messages.extend(
            [
                second.json()["choices"][0]["message"],
                dict(role="tool", content="43", tool_call_id="second"),
            ]
        )
        await self.post("", model="auto", messages=messages)
        self.assertIn("check totals", str(self.body))
        messages[0]["content"] = "another request"
        await self.post("", model="auto", messages=messages)
        self.assertNotIn("check totals", str(self.body))

    async def test_workflow_verification_buffers_and_corrects(self):
        self.images["enabled"] = False
        self.auto.update(enabled=False, verify_final=True, verifier_model_id="small")
        self.infer.side_effect = [
            answer("wrong draft"),
            answer("REVISE fix totals"),
            answer("corrected"),
            answer("PASS"),
        ]
        r = await self.post("add", model="auto", stream=True)
        self.assertIn("corrected", r.text)
        self.assertNotIn("wrong draft", r.text)
        self.assertIn("[DONE]", r.text)
        self.assertEqual(
            [c.args[1]["model"] for c in self.infer.await_args_list],
            ["big", "small", "big", "small"],
        )
        self.assertNotIn("tools", self.infer.await_args_list[2].args[1])

    async def test_workflow_correction_limit_and_direct_bypass(self):
        self.images["enabled"] = False
        self.auto.update(verify_final=True, correction_attempts=0)
        self.infer.side_effect = [
            answer("draft"),
            answer("REVISE check"),
            answer("direct"),
        ]
        r = await self.post("hi", model="auto")
        self.assertIn("unverified", r.text)
        await self.post("hi", model="big")
        self.assertEqual(self.infer.await_count, 3)

    async def test_workflow_image_milestone_no_replay(self):
        self.auto.update(enabled=False, review_milestones=True, verify_final=True)
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="hero", continue_text=True)]),
            answer("finish the site"),
            answer("built"),
            answer("REVISE missing tests"),
            answer("tests pending"),
            answer("PASS"),
        ]
        r = await self.post("create", model="auto")
        self.assertIn("finish the site", str(self.infer.await_args_list[2].args[1]))
        self.assertIn(URL, r.text)
        self.assertIn("tests pending", r.text)
        self.paint.assert_awaited_once()

    async def test_workflow_client_milestone_and_pending_calls(self):
        self.images["enabled"] = False
        self.auto.update(
            review_milestones=True, verify_final=True, milestone_model_id="small"
        )
        self.infer.side_effect = [
            answer("fix build"),
            answer(
                None,
                tool_calls=[
                    dict(id="next", function=dict(name="edit", arguments="{}"))
                ],
            ),
        ]
        r = await self.post(
            "",
            model="auto",
            messages=[
                dict(role="user", content="build"),
                dict(role="tool", content="compiler failed", tool_call_id="x"),
            ],
        )
        self.assertIn("compiler failed", str(self.infer.await_args_list[0].args[1]))
        self.assertIn("fix build", str(self.body))
        self.assertIn("next", r.text)
        self.assertEqual(self.infer.await_count, 2)

    async def test_workflow_invalid_verdict_and_structured_bypass(self):
        self.images["enabled"] = False
        self.auto.update(enabled=False, verify_final=True)
        self.infer.side_effect = [
            answer("draft"), answer("unclear"), answer("draft"), answer("unclear"),
            answer('{"valid":true}'),
        ]
        r = await self.post("hi", model="auto")
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "draft")
        self.auto["fallback_to_original"] = False
        self.assertEqual((await self.post("hi", model="auto")).status_code, 502)
        r = await self.post("hi", model="auto", response_format={"type":"json_object"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.infer.await_count, 5)

    async def test_vision_before_layers(self):
        self.images["enabled"] = False
        self.auto.update(
            image_to_text=True,
            layers=[dict(name="Check", model_id="small", system_prompt="check")],
        )
        pic = dict(type="image_url", image_url=dict(url="data:image/png;base64,AA=="))
        self.infer.side_effect = [answer("Error 42"), answer("review"), answer("ok")]
        r = await self.post([pic, pic], model="auto")
        self.assertEqual(r.status_code, 200)
        vision, layer, final = [c.args[1] for c in self.infer.await_args_list]
        self.assertEqual(vision["messages"][1]["content"][1], pic)
        for body in (layer, final):
            self.assertNotIn("image_url", str(body))
            self.assertEqual(str(body).count("Error 42"), 2)
        self.assertIn("review", str(final))

    async def test_vision_failure_and_direct_bypass(self):
        self.images["enabled"] = False
        self.auto.update(image_to_text=True)
        pic = dict(type="image_url", image_url=dict(url="data:image/png;base64,AA=="))
        self.infer.side_effect = [answer("ok"), answer(""), answer("ok"), answer("")]
        await self.post([pic], model="big")
        self.assertEqual(self.infer.await_count, 1)
        await self.post([pic], model="auto")
        self.assertEqual(self.body["messages"][-1]["content"], [pic])
        self.auto["fallback_to_original"] = False
        self.assertEqual((await self.post([pic], model="auto")).status_code, 502)

    async def test_sixteen_layers_reach_execution_in_order(self):
        self.images["enabled"] = False
        self.auto.update(
            enabled=False,
            layers=[
                dict(name=str(i), model_id="small", system_prompt=f"step {i}")
                for i in range(16)
            ],
        )
        self.infer.side_effect = [answer(f"note-{i}.") for i in range(16)] + [
            answer("final")
        ]
        result = await self.post("test", model="auto")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.infer.await_count, 17)
        content = self.body["messages"][-1]["content"]
        self.assertEqual(content.count("note-"), 16)
        self.assertTrue(content.endswith("note-15."))

    async def test_ordered_layers_after_compaction(self):
        self.images["enabled"] = False
        self.auto["layers"] = [
            dict(name="Plan", model_id="small", system_prompt="Plan it", top_p=0.7),
            dict(name="Review", model_id="big", system_prompt="Check it", seed=0),
            dict(
                name="Decide", model_id="big", system_prompt="Pick one", max_tokens=50
            ),
        ]
        self.infer.side_effect = [
            answer(x) for x in ("Test alpha", "plan", "review", "decision", "done")
        ]
        r = await self.post(
            "Please please test alpha",
            model="auto",
            temperature=0.8,
            tools=[{"type": "function"}],
        )
        self.assertEqual(r.status_code, 200)
        calls = [c.args[1] for c in self.infer.await_args_list]
        self.assertEqual(
            [c["model"] for c in calls], ["small", "small", "big", "big", "big"]
        )
        self.assertEqual(calls[1]["messages"][1]["content"], "Test alpha")
        self.assertEqual(calls[1]["top_p"], 0.7)
        self.assertEqual(calls[2]["seed"], 0)
        self.assertEqual(calls[3]["max_tokens"], 50)
        self.assertEqual(calls[2]["messages"][0]["content"], "Check it")
        self.assertIn("plan", calls[2]["messages"][1]["content"])
        self.assertIn("review", calls[3]["messages"][1]["content"])
        for c in calls[1:4]:
            self.assertNotIn("tools", c)
            self.assertFalse(c["stream"])
        for part in ("Test alpha", "plan", "review", "decision"):
            self.assertIn(part, self.body["messages"][-1]["content"])
        self.assertEqual(self.body["temperature"], 0.8)
        self.assertNotIn("seed", self.body)
        self.assertIn("tools", self.body)

    async def test_layers_only_explicit_auto_user_text(self):
        self.images["enabled"] = False
        self.auto.update(
            enabled=False,
            layers=[dict(name="Plan", model_id="small", system_prompt="Plan it")],
        )
        for model in ("big", "gateway", None):
            await self.post("hello", model=model)
        await self.post(
            "",
            model="auto",
            messages=[dict(role="tool", tool_call_id="abc", content="output")],
        )
        self.assertEqual(self.infer.await_count, 4)
        await self.post(
            "",
            model="auto",
            messages=[
                dict(role="system", content="private"),
                dict(
                    role="user",
                    content=[
                        dict(type="text", text="hi"),
                        dict(type="file", file={"file_id": "x"}),
                    ],
                ),
            ],
        )
        self.assertEqual(self.infer.await_count, 6)
        layer = self.infer.await_args_list[-2].args[1]
        self.assertEqual(layer["messages"][1]["content"], "hi")
        self.assertNotIn("private", str(layer))
        self.assertEqual(self.body["messages"][-1]["content"][1]["type"], "file")

    async def test_layer_failure_policy(self):
        self.images["enabled"] = False
        self.auto["layers"] = [
            dict(name="Plan", model_id="small", system_prompt="Plan it")
        ]
        self.infer.side_effect = [
            answer("", tool_calls=[call(prompt="x")]),
            answer("ok"),
            TimeoutError(),
        ]
        self.assertEqual((await self.post("hi", model="auto")).status_code, 200)
        self.assertEqual(self.body["messages"][-1]["content"], "hi")
        self.paint.assert_not_awaited()
        self.auto["fallback_to_original"] = False
        self.assertEqual((await self.post("hi", model="auto")).status_code, 502)
        self.assertEqual(self.infer.await_count, 3)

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

    async def test_image_then_external_then_final(self):
        import base64

        external = {"type": "function", "function": {"name": "save_asset"}}
        save = {
            "id": "save1",
            "type": "function",
            "function": {"name": "save_asset", "arguments": json.dumps({"url": URL})},
        }
        turns = [
            dict(role="system", content="Make a site"),
            dict(role="user", content="Build it"),
            dict(role="assistant", tool_calls=[{**save, "id": "previous"}]),
            dict(role="tool", tool_call_id="previous", content="ready"),
        ]
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="product", continue_text=True)]),
            answer("Saving", tool_calls=[save]),
            answer("Done"),
        ]
        r = await self.post("", model="auto", messages=turns, tools=[external])
        choice = r.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertEqual(msg["tool_calls"], [save])
        self.assertIn(f"![Generated image 1]({URL})", msg["content"])
        data = msg["images"][0]["image_url"]["url"]
        self.assertTrue(data.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(data.split(",")[1]), self.png.read_bytes())
        self.assertEqual(self.body["tools"], [external])
        history = self.body["messages"]
        self.assertEqual(history[:-2], turns)
        self.assertEqual(history[-1]["role"], "tool")
        self.assertEqual(
            history[-1]["tool_call_id"], history[-2]["tool_calls"][0]["id"]
        )
        self.assertIn(URL, history[-1]["content"])
        self.assertNotIn("base64", str(self.body))
        turns.extend([msg, dict(role="tool", tool_call_id="save1", content="saved")])
        r = await self.post("", model="auto", messages=turns, tools=[external])
        self.assertIn("Done", r.text)
        self.assertNotIn("base64", str(self.body))
        self.assertEqual(self.body["tools"][-1]["function"]["name"], "generate_image")
        self.paint.assert_awaited_once()

    async def test_continuation_retry_does_not_repaint(self):
        req = httpx.Request("POST", "http://test")
        failure = httpx.HTTPStatusError(
            "template", request=req, response=httpx.Response(500, request=req)
        )
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="product", continue_text=True)]),
            failure,
            answer("Finished"),
        ]
        r = await self.post("Make a page", stream=True, tool_choice="auto")
        self.assertIn("Finished", r.text)
        self.assertEqual(r.text.count("data:image/png;base64,"), 1)
        self.assertEqual(r.text.count("[DONE]"), 1)
        self.assertNotIn("tool_choice", self.body)
        self.assertNotIn("tools", self.body)
        self.assertEqual([m["role"] for m in self.body["messages"]], ["system", "user"])
        self.assertIn(URL, self.body["messages"][0]["content"])
        self.paint.assert_awaited_once()

    async def test_structured_continuation_preserves_initial_system(self):
        self.images.update(invocation_mode="structured")
        self.infer.side_effect = [
            answer(
                '<generate_image>{"prompt":"scene","continue_text":true}</generate_image>'
            ),
            answer("Caption"),
        ]
        r = await self.post(
            "",
            messages=[
                dict(role="system", content="Short answers"),
                dict(role="user", content="Picture and caption"),
            ],
        )
        self.assertIn("Caption", r.text)
        history = self.body["messages"]
        self.assertEqual([m["role"] for m in history], ["system", "user"])
        self.assertTrue(history[0]["content"].startswith("Short answers"))
        self.assertIn(URL, history[0]["content"])
        self.paint.assert_awaited_once()

    async def test_chat_image_formats(self):
        for mode in ("inline", "markdown", "url"):
            r = await self.post("sky", "paint", image_response_format=mode)
            msg = r.json()["choices"][0]["message"]
            self.assertEqual("images" in msg, mode == "inline")
            self.assertEqual("![" in msg["content"], mode != "url")
        r = await self.post("normal text", image_response_format="markdown")
        self.assertNotIn("image_response_format", self.body)
        self.assertNotIn("images", r.json()["choices"][0]["message"])

    async def test_missing_continuation_flag_with_client_tools(self):
        tool = {"type": "function", "function": {"name": "save_asset"}}
        save = {
            "id": "save1",
            "type": "function",
            "function": {"name": "save_asset", "arguments": "{}"},
        }
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="controller")]),
            answer(None, tool_calls=[save]),
        ]
        r = await self.post("Design a site", tools=[tool], stream=True)
        schema = self.infer.await_args_list[0].args[1]["tools"][-1]["function"][
            "parameters"
        ]
        self.assertIn("continue_text", schema["required"])
        self.assertIn("save_asset", r.text)
        self.assertIn('"finish_reason":"tool_calls"', r.text)
        self.assertEqual(r.text.count("[DONE]"), 1)
        self.paint.assert_awaited_once()

    async def test_explicit_image_only_with_client_tools(self):
        tool = {"type": "function", "function": {"name": "save_asset"}}
        self.infer.return_value = answer(
            None, tool_calls=[call(prompt="sky", continue_text=False)]
        )
        r = await self.post("Draw the sky", tools=[tool])
        self.assertIn("data:image/png;base64,", r.text)
        self.infer.assert_awaited_once()
        self.paint.assert_awaited_once()

    async def test_rejected_pair_recovers_with_client_inspection(self):
        view = dict(type="function", function=dict(name="view_image"))
        views = [
            dict(
                id=f"view{i}",
                type="function",
                function=dict(
                    name="view_image", arguments=json.dumps({"path": f"photo{i}.png"})
                ),
            )
            for i in range(2)
        ]
        turns = [
            dict(role="system", content="Build the site."),
            dict(role="user", content="Inspect both local images."),
            dict(
                role="assistant",
                content="![Generated image 1](https://gateway.test/photo1.png)",
            ),
            dict(
                role="tool",
                tool_call_id="download",
                content="Saved photo0.png and photo1.png",
            ),
        ]
        self.infer.side_effect = [
            answer(
                None,
                tool_calls=[
                    call(prompt="sensitive photo"),
                    {**call(prompt="other"), "id": "second"},
                ],
            ),
            answer("Inspecting both.", tool_calls=views),
            answer("The site is ready."),
        ]
        with self.assertLogs("api.openai", level="INFO") as events:
            r = await self.post("", messages=turns, tools=[view], stream=True)
        self.assertIn("reason=image_limit", str(events.output))
        self.assertNotIn("sensitive photo", str(events.output))
        self.assertNotIn("failed", r.text)
        self.assertEqual(r.text.count("[DONE]"), 1)
        self.assertEqual(r.text.count("view_image"), 2)
        self.assertIn('"finish_reason":"tool_calls"', r.text)
        self.assertEqual(self.infer.await_count, 2)
        self.assertEqual(self.body["messages"][1:], turns[1:])
        self.assertIn("per-request limit is 1", self.body["messages"][0]["content"])
        self.assertEqual(len(self.body["tools"]), 2)
        turns.append(dict(role="assistant", tool_calls=views))
        turns.extend(
            dict(role="tool", tool_call_id=v["id"], content="Image inspected")
            for v in views
        )
        r = await self.post("", messages=turns, tools=[view])
        self.assertIn("site is ready", r.text)
        self.paint.assert_not_awaited()

    async def test_corrected_batch_only_executes_valid_turn(self):
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="two", count=2)]),
            answer(None, tool_calls=[call(prompt="one", continue_text=False)]),
        ]
        r = await self.post(
            "Create a hero",
            tools=[dict(type="function", function=dict(name="edit_file"))],
        )
        self.assertIn(URL, r.text)
        self.paint.assert_awaited_once()
        self.assertEqual(self.paint.await_args.args[0], "one")

    async def test_rejected_mixed_batch_preserves_pending_client_calls(self):
        view = dict(
            id="inspect",
            type="function",
            function=dict(name="view_image", arguments="{}"),
        )
        self.infer.return_value = answer(
            None,
            tool_calls=[
                view,
                call(prompt="first"),
                {**call(prompt="second"), "id": "another"},
            ],
        )
        r = await self.post(
            "Inspect and create",
            tools=[dict(type="function", function=dict(name="view_image"))],
        )
        choice = r.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"], [view])
        self.assertIn("per-request limit is 1", choice["message"]["content"])
        self.infer.assert_awaited_once()
        self.paint.assert_not_awaited()

    async def test_bounded_rejection_and_private_validation(self):
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="first", width=1920, height=1088)]),
            answer(None, tool_calls=[call(prompt="second", private_value="secret")]),
        ]
        with self.assertLogs("api.openai", level="INFO") as events:
            r = await self.post(
                "test", tools=[dict(type="function", function=dict(name="view_image"))]
            )
        self.assertIn("reason=unsupported_size", str(events.output))
        self.assertIn("reason=invalid_arguments", str(events.output))
        self.assertNotIn("private_value", str(events.output) + r.text)
        self.assertNotIn("secret", str(events.output) + r.text)
        self.assertIn("supported parameters", r.text)
        self.infer.assert_awaited()
        self.assertEqual(self.infer.await_count, 2)
        self.paint.assert_not_awaited()

    async def test_execution_failure_never_replans(self):
        self.infer.return_value = answer(None, tool_calls=[call(prompt="one")])
        self.paint.side_effect = HTTPException(502, "internal")
        r = await self.post(
            "draw", tools=[dict(type="function", function=dict(name="view_image"))]
        )
        self.assertIn("image backend", r.text)
        self.infer.assert_awaited_once()
        self.paint.assert_awaited_once()

    async def test_viewer_after_generation_then_file_edit(self):
        tools = [
            dict(type="function", function=dict(name=name))
            for name in ("save_asset", "view_image", "edit_file")
        ]

        def use(name, **kwargs):
            return dict(
                id=name,
                type="function",
                function=dict(name=name, arguments=json.dumps(kwargs)),
            )

        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="industrial", continue_text=False)]),
            answer(None, tool_calls=[use("save_asset", url=URL)]),
            answer(None, tool_calls=[use("view_image", path="assets/hero.png")]),
            answer(None, tool_calls=[use("edit_file", path="style.css")]),
        ]
        turns = [
            dict(role="user", content="Create the product photo and build the site.")
        ]
        for name, result in [
            ("save_asset", "Saved assets/hero.png"),
            ("view_image", "Displayed"),
            ("edit_file", "Saved stylesheet"),
        ]:
            r = await self.post("", messages=turns, tools=tools)
            choice = r.json()["choices"][0]
            msg = choice["message"]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(msg["tool_calls"][0]["function"]["name"], name)
            if name == "save_asset":
                first = self.infer.await_args_list[0].args[1]
                self.assertIn(
                    "view_image once per new image", first["messages"][0]["content"]
                )
                self.assertIn("confirmed path", self.body["messages"][-1]["content"])
                self.assertIn(URL, msg["content"])
                self.assertNotIn("![Generated image", msg["content"])
                self.assertIn(
                    "data:image/png;base64,", msg["images"][0]["image_url"]["url"]
                )
            turns.extend([msg, dict(role="tool", tool_call_id=name, content=result)])
        self.paint.assert_awaited_once()

    async def test_length_after_tool_retries_small_complete_edit(self):
        from llm.client import collect_turn

        async def chunks():
            delta = dict(
                tool_calls=[
                    dict(
                        index=0,
                        id="unfinished",
                        type="function",
                        function=dict(
                            name="edit_file", arguments='{"content":"DO_NOT_SEND'
                        ),
                    )
                ]
            )
            yield b"data: " + json.dumps(dict(choices=[dict(delta=delta)])).encode()
            yield b'data: {"choices":[{"finish_reason":"length","delta":{}}],"usage":{"completion_tokens":8192}}'
            yield b"data: [DONE]"

        edit = dict(
            id="new",
            type="function",
            function=dict(name="edit_file", arguments='{"content":"body {}"}'),
        )
        self.infer.side_effect = [
            await collect_turn(chunks()),
            answer(None, tool_calls=[edit]),
        ]
        tools = [dict(type="function", function=dict(name="edit_file"))]
        messages = [
            dict(role="system", content="Client instructions"),
            dict(role="user", content="Build the website"),
            dict(role="tool", tool_call_id="assets", content="Assets ready"),
        ]
        with self.assertLogs("api.openai", level="INFO") as logs:
            r = await self.post(
                "", tools=tools, stream=True, messages=messages, max_tokens=8192
            )
        self.assertIn("finish=length completion_tokens=8192", str(logs.output))
        self.assertNotIn("DO_NOT_SEND", str(logs.output) + r.text + str(self.body))
        self.assertIn('"finish_reason":"tool_calls"', r.text)
        self.assertEqual(r.text.count("[DONE]"), 1)
        self.assertEqual(self.body["max_tokens"], 8192)
        self.assertEqual(self.body["messages"][1:-1], messages[1:])
        self.assertIn("Client instructions", self.body["messages"][0]["content"])
        self.assertIn("[Gateway delivery notice]", self.body["messages"][-1]["content"])
        self.assertNotIn("delivery notice", str(self.infer.await_args_list[0]))
        self.assertEqual(len(self.body["tools"]), 2)
        self.assertEqual(self.infer.await_count, 2)

    async def test_no_tool_delta_on_length_after_edit(self):
        cut = answer("Starting on the stylesheet")
        cut["choices"][0]["finish_reason"] = "length"
        self.infer.side_effect = [cut, answer("Done")]
        turns = [
            dict(role="user", content="Build it"),
            dict(role="tool", tool_call_id="previous", content="assets ready"),
        ]
        r = await self.post(
            "",
            messages=turns,
            tools=[dict(type="function", function=dict(name="edit_file"))],
        )
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "Done")

    async def test_repeated_truncation_never_dispatches(self):
        cut = answer("part", tool_calls=[call(prompt="don't render")])
        cut["choices"][0]["finish_reason"] = "length"
        self.infer.return_value = cut
        r = await self.post("Create a poster", max_tokens=32)
        choice = r.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("tool_calls", choice["message"])
        self.assertIn("output limit", choice["message"]["content"])
        self.assertEqual(self.infer.await_count, 2)
        self.paint.assert_not_awaited()

    async def test_plain_text_length_preserved(self):
        cut = answer("partial")
        cut["choices"][0]["finish_reason"] = "length"
        self.infer.return_value = cut
        r = await self.post("Explain", max_tokens=1)
        self.assertEqual(r.json(), cut)
        self.infer.assert_awaited_once()

    async def test_truncated_image_continuation_reuses_result(self):
        view = dict(
            id="v",
            type="function",
            function=dict(name="view_image", arguments=json.dumps({"url": URL})),
        )
        cut = answer(None, tool_calls=[view])
        cut["choices"][0]["finish_reason"] = "length"
        self.infer.side_effect = [
            answer(None, tool_calls=[call(prompt="photo")]),
            cut,
            answer(None, tool_calls=[view]),
        ]
        r = await self.post(
            "Create a product photo",
            tools=[dict(type="function", function=dict(name="view_image"))],
        )
        choice = r.json()["choices"][0]
        self.assertEqual(choice["message"]["tool_calls"], [view])
        self.assertIn(URL, self.body["messages"][-2]["content"])
        self.assertEqual(len(self.body["tools"]), 1)
        self.paint.assert_awaited_once()

    async def test_large_multiturn_chat_body(self):
        # Match the reported request size without spending tokens on synthetic media.
        body = json.dumps(
            dict(model="big", messages=[dict(role="user", content="hello")])
        ).encode()
        r = await self.client.post("/v1/chat/completions", content=body.ljust(10567246))
        self.assertEqual(r.status_code, 200)
        self.infer.assert_awaited_once()

    async def test_chat_body_boundaries(self):
        from app import chat_body_limit

        self.assertEqual(chat_body_limit({}), 64 * 1024**2)
        self.assertEqual(
            chat_body_limit({"gateway": {"max_chat_body_mib": 32}}), 32 * 1024**2
        )
        for bad in (0, -1, True, "big"):
            with self.assertRaises(ValueError):
                chat_body_limit({"gateway": {"max_chat_body_mib": bad}})
        body = json.dumps(
            dict(model="big", messages=[dict(role="user", content="hello")])
        ).encode()

        async def chunks(extra):
            yield body[:10]
            yield body[10:] + extra

        with patch("app.MAX_CHAT_BODY", len(body)):
            for content in (body, chunks(b"")):
                r = await self.client.post("/v1/chat/completions", content=content)
                self.assertEqual(r.status_code, 200)
            for content in (body + b" ", chunks(b" ")):
                r = await self.client.post("/v1/chat/completions", content=content)
                self.assertEqual(r.status_code, 413)
                self.assertEqual(r.json()["error"]["type"], "invalid_request_error")
            self.assertEqual(self.infer.await_count, 2)

    async def test_non_chat_body_limit(self):
        with patch("app.MAX_BODY_SIZE", 3):
            r = await self.client.post("/v1/completions", content=b"test")
            self.assertEqual(r.status_code, 413)
            self.assertIn("3 bytes", r.json()["error"]["message"])


class NamedProfileTests(unittest.IsolatedAsyncioTestCase):
    """Multiple auto-mode profiles with their own reasoning layers."""

    def setUp(self):
        self.auto = dict(
            compaction_model_id="small",
            execution_model_id="big",
            min_prompt_tokens=3,
            policy="always",
        )
        import tempfile, sys

        self.images = dict(
            enabled=False,
            model="paint",
            sd_cli=sys.executable,
            vae=__file__,
            llm=__file__,
            diffusion_model=__file__,
            output_directory=self.enterContext(tempfile.TemporaryDirectory()),
        )
        models = {k: {"endpoint": "http://local"} for k in ("small", "big", "fast")}
        self.config = dict(
            models=models,
            image_generation=self.images,
            auto_compact={
                **self.auto,
                "Software Engineer": dict(
                    self.auto,
                    execution_model_id="fast",
                    layers=[
                        dict(name="Plan", model_id="small", system_prompt="Plan it"),
                        dict(name="Review", model_id="small", system_prompt="Review it"),
                    ],
                ),
            },
        )
        registry = ModelRegistry(models)
        self.infer = AsyncMock(return_value=answer("ok"))
        self.endpoint = AsyncMock(return_value="http://local")
        from api import auth, openai
        from managers.model_manager import model_manager

        for obj, key, value in [
            (auth, "authorize", lambda _: None),
            (openai, "authorize", lambda _: None),
            (openai, "router_manager", RouterManager({}, registry, None)),
            (model_manager, "config", self.config),
            (model_manager, "registry", registry),
            (model_manager, "get_endpoint", self.endpoint),
            (model_manager, "_request_lock", asyncio.Lock()),
            (openai.client, "completion", self.infer),
        ]:
            self.enterContext(patch.object(obj, key, value))
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def post(self, text, model="big"):
        r = await self.client.post(
            "/v1/chat/completions",
            json=dict(messages=[dict(role="user", content=text)], model=model),
        )
        self.assertFalse(model_manager._request_lock.locked())
        return r

    @property
    def body(self):
        return self.infer.await_args.args[1]

    async def test_profile_selection_with_legacy_routes(self):
        self.config["routes"] = {"Software Engineer": {"model": "big"}, "image_gen": {"model": "paint"}}
        self.config["auto_compact"]["layers"] = [
            dict(name="Default", model_id="big", system_prompt="Default only")
        ]
        ids = [m["id"] for m in (await self.client.get("/v1/models")).json()["data"]]
        self.assertNotIn("image_gen", ids)
        for name, expected in [("Software Engineer", ["small", "small", "fast"]),
                               ("auto", ["big", "big"]), ("fast", ["fast"])]:
            self.infer.reset_mock()
            r = await self.post("hi", model=name)
            self.assertEqual(r.status_code, 200)
            self.assertEqual([c.args[1]["model"] for c in self.infer.await_args_list], expected)
            self.assertEqual(r.headers["X-Model-Route"], {"auto": "auto_compact", "fast": "explicit"}.get(name, name))

    async def test_named_stream_uses_selected_profile(self):
        async def stream(endpoint, body, timeout):
            self.assertEqual(body["model"], "fast")
            self.assertIn("Optional advice from layer 2", body["messages"][-1]["content"])
            yield b"data: [DONE]\n\n"

        with patch.object(openai.client, "stream", stream):
            response = await self.client.post("/v1/chat/completions", json={
                "model": "Software Engineer", "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            })
        self.assertEqual(response.headers["X-Model-Route"], "Software Engineer")
        self.assertIn("[DONE]", response.text)

    async def test_named_workflow_isolation(self):
        mode = self.config["auto_compact"]["Software Engineer"]
        mode.update(persist_brief=True, review_milestones=True, verify_final=True,
                    verifier_model_id="big", milestone_model_id="small")
        tool = dict(id="read1", type="function", function=dict(name="read", arguments="{}"))
        self.infer.side_effect = [
            answer("plan"), answer("review brief"), answer(None, tool_calls=[tool]),
            answer("default"), answer("check files"), answer("done"), answer("PASS"),
        ]
        first = await self.post("hi", model="Software Engineer")
        history = [dict(role="user", content="hi"), first.json()["choices"][0]["message"],
                   dict(role="tool", content="results", tool_call_id="read1")]
        for name in ("auto", "Software Engineer"):
            r = await self.client.post("/v1/chat/completions", json=dict(model=name, messages=history))
            self.assertEqual(r.status_code, 200)
        inputs = [c.args[1] for c in self.infer.await_args_list]
        self.assertNotIn("review brief", str(inputs[3]))
        self.assertIn("review brief", str(inputs[5]))
        self.assertIn("check files", str(inputs[5]))
        self.assertEqual([x["model"] for x in inputs[-3:]], ["small", "fast", "big"])
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "done")

    async def test_named_profile_runs_its_own_layers(self):
        r = await self.post("design a rate limiter", model="Software Engineer")
        self.assertEqual(r.status_code, 200)
        # compaction (small) + 2 layers (small) + execution (fast)
        self.assertEqual(self.infer.await_count, 4)
        self.assertEqual(self.body["model"], "fast")
        # Advice from both layers is appended to the user text.
        content = self.body["messages"][-1]["content"]
        self.assertIn("Optional advice from layer 1", content)
        self.assertIn("Optional advice from layer 2", content)

    async def test_default_profile_unaffected_by_named_profile(self):
        # "auto" still uses the flat top-level settings and runs no layers.
        r = await self.post("please explain rate limiting", model="auto")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.infer.await_count, 2)  # compaction + execution
        self.assertEqual(self.body["model"], "big")

    async def test_legacy_gateway_skips_layers(self):
        r = await self.post("hello", model="gateway")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.infer.await_count, 1)
        self.assertEqual(self.body["model"], "big")

    async def test_profile_validation_rejects_bad_model(self):
        self.config["auto_compact"]["Broken"] = dict(
            self.auto, execution_model_id="missing"
        )
        r = await self.post("hi", model="Broken")
        self.assertEqual(r.status_code, 400)

    async def test_image_id_shadowed_by_profile_is_not_advertised(self):
        # The image runtime ID is the model's dedicated image route. A named
        # auto mode that shares the name serves the pipeline, so /v1/models
        # must advertise exactly one entry for it and it must be the profile.
        self.config["image_generation"] = dict(
            self.images, enabled=True, aliases=["gpt-image-1"]
        )
        self.config["auto_compact"]["image_gen"] = dict(
            self.auto, execution_model_id="fast"
        )
        result = await self.client.get("/v1/models")
        self.assertEqual(result.status_code, 200)
        ids = [model["id"] for model in result.json()["data"]]
        self.assertEqual(ids.count("image_gen"), 1)
        self.assertEqual(
            next(m["owned_by"] for m in result.json()["data"] if m["id"] == "image_gen"),
            "ai-gateway",
        )
        # The unshadowed alias is still advertised as an image route.
        self.assertIn("gpt-image-1", ids)

    async def test_named_profiles_are_advertised_but_broken_ones_are_not(self):
        # profiles_config() only treats dict-valued nested sections as named
        # profiles, so a broken profile with a non-dict value is not advertised
        # (and not a profile at all).
        self.config["auto_compact"]["Broken"] = "not-a-profile"
        result = await self.client.get("/v1/models")
        ids = [model["id"] for model in result.json()["data"]]
        self.assertIn("Software Engineer", ids)
        self.assertIn("auto", ids)
        self.assertNotIn("Broken", ids)

    async def test_rename_via_router_display(self):
        from managers.router_manager import RouterManager

        registry = ModelRegistry(self.config["models"])
        router = RouterManager({}, registry)  # no manager: legacy behavior
        self.assertEqual(router.resolve_model("big"), "big")
        with_manager = RouterManager({}, registry, type("M", (), {"config": self.config})())
        self.assertEqual(with_manager.resolve_model("Software Engineer"), "fast")
        self.assertEqual(with_manager.resolve_display("Software Engineer"), "Software Engineer")
