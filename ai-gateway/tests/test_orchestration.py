import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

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




class ChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.auto = dict(
            compaction_model_id="small",
            execution_model_id="big",
            min_prompt_tokens=3,
            policy="always",
        )
        models = {k: {"endpoint": "http://local"} for k in ("small", "big")}
        self.config = dict(
            models=models, auto_compact=self.auto
        )
        registry = ModelRegistry(models)
        self.infer = AsyncMock(return_value=answer("ok"))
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

    async def test_workflow_client_milestone_and_pending_calls(self):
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
        self.auto["fallback_to_original"] = False
        self.assertEqual((await self.post("hi", model="auto")).status_code, 502)
        self.assertEqual(self.infer.await_count, 3)

    async def test_auto(self):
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

    async def test_client_owned_tool(self):
        external = {"type": "function", "function": {"name": "generate_image"}}
        self.infer.return_value = answer(
            None, tool_calls=[call(prompt="hero", continue_text=True)]
        )
        r = await self.post("Draw a fox", tools=[external])
        self.assertEqual(self.body["tools"], [external])
        self.assertIn("tool_calls", r.text)

    async def test_auto_disabled(self):
        self.auto["enabled"] = False
        await self.post("Implement a long program", "auto")
        self.infer.assert_awaited_once()
        self.assertEqual(self.body["model"], "big")

    async def test_visual_compaction_falls_back_if_request_disappears(self):
        text = "Please build a page and generate a purple hero image"
        self.infer.side_effect = [answer("Build a page"), answer("ok")]
        await self.post(text, model="auto")
        self.assertEqual(self.body["messages"][-1]["content"], text)
        self.assertNotIn("tools",self.body)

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

    async def test_external_tool_image_passthrough(self):
        pic = dict(type="image_url",image_url=dict(url="data:image/png;base64,AA=="))
        turns = [
            dict(role="system",content="Inspect the result"),
            dict(role="user",content="Inspect"),
            dict(role="assistant",content=None,tool_calls=[call(prompt="hero")]),
            dict(role="tool",tool_call_id="image1",content=[pic]),
        ]
        r=await self.post("", "big", messages=turns)
        self.assertEqual(r.status_code,200)
        self.assertEqual(self.body["messages"],turns)

    async def test_tool_followup(self):
        turns = [
            dict(role="user", content="Build a site and generate an image"),
            dict(role="assistant", content=None, tool_calls=[{"id": "x"}]),
            dict(role="tool", tool_call_id="x", content="ready"),
        ]
        self.infer.return_value=answer("Done")
        r=await self.post("", "auto", messages=turns)
        self.assertEqual(r.status_code,200)
        self.assertEqual(self.body["messages"],turns)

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
        result = await collect_turn(chunks(True))
        self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"],"generate_image")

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
        self.assertEqual(len(self.body["tools"]), 1)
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
        r = await self.post("Create a poster", max_tokens=32, tools=[{"type":"function"}])
        choice = r.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("tool_calls", choice["message"])
        self.assertIn("output limit", choice["message"]["content"])
        self.assertEqual(self.infer.await_count, 2)

    async def test_plain_text_length_preserved(self):
        cut = answer("partial")
        cut["choices"][0]["finish_reason"] = "length"
        self.infer.return_value = cut
        r = await self.post("Explain", max_tokens=1)
        self.assertEqual(r.json(), cut)
        self.infer.assert_awaited_once()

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
        models = {k: {"endpoint": "http://local"} for k in ("small", "big", "fast")}
        self.config = dict(
            models=models,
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
