"""Chat stages run inside one gateway admission. Internal calls bypass routing."""

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict
from copy import deepcopy


import httpx
from fastapi import HTTPException


from api.images import generate_image
from llm.eligibility import evaluate, observe
from tools.internal import Dispatcher, ImageArgs, compatibility
from managers.router_manager import AUTO, STRUCTURED, settings, text_models

logger = logging.getLogger("api.openai")


def event(message):
    logger.info("Orchestration %s", message)


def message_text(message):
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    return [
        p["text"]
        for p in content or []
        if p.get("type") == "text" and isinstance(p.get("text"), str)
    ]


def tokens(text):
    # Portable approximation for engines without a tokenizer endpoint.
    return len(re.findall(r"\w{1,5}|[^\w\s]", text))


def validate_compact(original, result):
    # Keep literal spans intact even when the surrounding prose changes.
    protected = re.findall(
        r"`[^`]+`|https?://\S+|(?<!\S)\S*[/\\]\S+|\b\d+(?:\.\d+)?(?:%|\s?[A-Za-z]{1,3}\b)?|\b\w+_\w+|\b[a-z]+[A-Z]\w*|\b(?:never|not|without|except|don't|images?|photos?|illustrations?|portraits?|drawings?|logos?|artwork|generate|draw)\b",
        original,
    )
    if (
        not result
        or len(result) > len(original)
        or tokens(result) > tokens(original)
        or any(x not in result for x in set(protected))
        or set(re.findall(r"\d+(?:\.\d+)?", result))
        != set(re.findall(r"\d+(?:\.\d+)?", original))
        or re.search(
            r"<generate_image|^(?:sure[!,]|here(?: is|'s)|compacted prompt:)",
            result,
            re.I,
        )
    ):
        raise ValueError("Invalid compaction")


# Single worker, serialized by ModelManager. Store only signed links and hashes.
RETRIES = OrderedDict()


class Chat:
    def __init__(self, manager, router, client, payload, request):
        self.manager, self.client = manager, client
        self.auto, self.image = settings(manager)
        self.config = manager.config.get("image_generation", {})
        self.payload = deepcopy(payload)
        self.messages = self.payload["messages"]
        self.last = self.messages[-1]
        self.parts = self.last.get("content") if self.last["role"] == "user" else None
        self.text = "\n".join(message_text(self.last)) if self.parts else ""
        self.dedicated = bool(
            self.config.get("enabled")
            and payload.get("model")
            and payload["model"]
            in [self.config.get("model"), *self.config.get("aliases", [])]
        )
        self.base = str(request.base_url)
        self.key = request.headers.get("idempotency-key")
        self.digest = (
            hashlib.sha256(
                json.dumps(
                    [
                        self.base,
                        request.headers.get("authorization"),
                        self.key,
                        payload,
                    ],
                    sort_keys=True,
                ).encode()
            ).digest()
            if self.key
            else None
        )
        self.alias = payload.get("model") in AUTO
        self.name = (
            payload["model"]
            if self.dedicated
            else (
                self.auto.execution_model_id
                if self.alias
                else router.resolve_model(payload["model"])
            )
        )

        self.mode = None
        self.urls = []
        self.seen = set()

    def check(self, name):
        if name not in text_models(self.manager):
            raise ValueError("Select a registered text model for orchestration.")

    async def infer(self, name, body, *, compact=False):
        self.check(name)
        model = self.manager.registry.get(name)
        start = time.monotonic()
        try:
            if compact and self.auto.policy == "when_loaded":
                endpoint = model.endpoint
            else:
                endpoint = await self.manager.get_endpoint(name)
        finally:
            if compact:
                self.load_seconds = time.monotonic() - start
        if compact:
            self.inference_started = time.monotonic()
        started = time.monotonic()
        stream = bool(not compact and self.mode and body.get("stream"))
        reply = await asyncio.wait_for(
            self.client.completion(
                endpoint, {**body, "model": name, "stream": stream}, model.timeout
            ),
            model.timeout,
        )
        event(
            f"Inference model={name} load={started - start:.3f}s duration={time.monotonic() - started:.3f}s"
        )
        timings = reply.get("timings") or {}
        if not compact and isinstance(timings, dict):
            rate = timings.get("prompt_per_second")
            if isinstance(rate, (int, float)) and rate > 0:
                observe(self.manager.states.get(name, {}), "prefill_tps", rate)
        return reply

    async def internal(self, name, instruction, text, temperature, *, compact=False):
        reply = await self.infer(
            name,
            {
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": text},
                ],
                "temperature": temperature,
                "n": 1,
            },
            compact=compact,
        )
        choice = reply["choices"][0]
        msg = choice["message"]
        if (
            choice.get("finish_reason") not in (None, "stop")
            or msg.get("tool_calls")
            or msg.get("refusal")
        ):
            raise ValueError("Invalid internal response")
        return msg["content"].strip()

    async def compact(self):
        cfg = self.auto
        name = cfg.compaction_model_id
        state = self.manager.states.get(name, {})
        before = tokens(self.text)
        history = sum(
            tokens(part)
            for msg in self.messages[:-1]
            if msg["role"] in ("assistant", "user") and not msg.get("tool_calls")
            for part in message_text(msg)
        )
        total = before + history
        target, key = self.last, "content"
        if isinstance(self.parts, list):
            texts = [p for p in self.parts if p.get("type") == "text"]
            if len(texts) == 1:
                target, key = texts[0], "text"
        protected = (isinstance(self.parts, list) and key == "content") or re.search(
            r"(?m)^\s*(?:def |class |function |import |from \S+ import |#include |const |let |var |\w+\s*=)|[{};]|\x60\x60\x60",
            self.text,
        )
        started = time.monotonic()
        self.load_seconds = 0
        self.inference_started = None
        after = before
        accepted = False
        decision = None
        reason = "invalid_config"
        try:
            decision = await evaluate(
                self.manager, cfg, total, 0 if protected else before
            )
            benefit = (
                "unknown" if decision.benefit is None else f"{decision.benefit:.3f}s"
            )
            event(
                f"Auto Compact evaluation input_tokens={total} threshold={cfg.min_prompt_tokens} policy={cfg.policy} compactor={name} loaded={state.get('state') == 'ready'} execution={self.name} estimated_benefit={benefit}"
            )
            if not decision.run:
                event(
                    f"Auto Compact skipped reason={decision.reason} selected=original"
                )
                return
            event(f"Auto Compact started model={name} reason={decision.reason}")
            reason = "inference_failure"
            result = await asyncio.wait_for(
                self.internal(
                    name, cfg.system_prompt, self.text, cfg.temperature, compact=True
                ),
                cfg.timeout_seconds,
            )
            after = tokens(result)
            reason = "invalid_output"
            validate_compact(self.text, result)
            ratio = (before - after) / before
            observe(state, "compact_ratio", ratio)
            observe(
                state,
                "compact_tps",
                before / max(0.001, time.monotonic() - self.inference_started),
            )
            if 100 * ratio < cfg.min_reduction_percent:
                reason = "insufficient_reduction"
            else:
                target[key] = result
                accepted = True
                reason = "none"
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                reason = "timeout"
            if not cfg.fallback_to_original:
                raise HTTPException(502, "Prompt compaction failed.") from exc
        finally:
            if decision is None or decision.run:
                now = time.monotonic()
                inference = (
                    now - self.inference_started if self.inference_started else 0
                )
                event(
                    f"Auto Compact completed tokens={before}->{after} saved={before - after} reduction={100 * (before - after) / max(1, before):.2f}% load={self.load_seconds:.3f}s inference={inference:.3f}s duration={now - started:.3f}s selected={'compacted' if accepted else 'original'} fallback={reason}"
                )

    async def prepare(self):
        p = self.payload
        if self.dedicated:
            if not self.text.strip():
                raise HTTPException(400, "Image model requires a user description.")
            return
        self.check(self.name)
        p["model"] = self.name
        if self.alias:
            await self.compact()
        defaults = self.manager.registry.get(self.name).defaults
        for field in (
            "tools",
            "tool_choice",
            "response_format",
            "n",
            "functions",
            "function_call",
        ):
            if field in defaults and field not in p:
                p[field] = deepcopy(defaults[field])
        self.dispatcher = Dispatcher(self)
        if self.dispatcher.grants:
            mode = compatibility(
                self.manager.config["models"].get(self.name, {}),
                self.image.invocation_mode,
            )
            event(
                f"InternalTools registered={','.join(self.dispatcher.grants)} model={self.name} mode={mode}"
            )
            if mode != "unsupported":
                self.mode = mode

    def echoes_instructions(self, text):
        # Avoid treating a short custom label as a substring ban on ordinary prose.
        prompt = self.image.system_prompt
        return (
            text.strip() == prompt
            or (len(prompt) >= 24 and prompt in text)
            or STRUCTURED in text
        )

    def image_size(self, args):
        if any(
            "<generate_image" in value or self.echoes_instructions(value)
            for value in (args.prompt, args.negative_prompt)
        ):
            raise ValueError("Invalid image description.")
        size = (
            self.payload.get("size")
            or self.config.get("allowed_sizes", ["1024x1024"])[0]
        )
        if args.width is not None or args.height is not None:
            size = f"{args.width}x{args.height}"
        if (
            not re.fullmatch(r"[1-9]\d{1,3}x[1-9]\d{1,3}", size)
            or any(not 64 <= int(v) <= 4096 or int(v) % 8 for v in size.split("x"))
            or size not in self.config.get("allowed_sizes", ["1024x1024"])
            or args.count + len(self.urls) > self.image.max_images
        ):
            raise ValueError("Unsupported image size or count")
        return size

    async def generate(self, args, source):
        size = self.image_size(args)
        if args.prompt in self.seen:
            raise ValueError("Duplicate image")
        event(
            f"Image validated source={source} engine={self.config.get('model')} prompt_tokens={tokens(args.prompt)} count={args.count} size={size}"
        )
        self.seen.add(args.prompt)
        start = time.monotonic()
        old = len(self.urls)
        try:
            for _ in range(args.count):
                key = (self.digest, len(self.urls))
                now = time.monotonic()
                if self.key and key in RETRIES and RETRIES[key][0] > now:
                    self.urls.append(RETRIES[key][1])
                    continue
                result = await generate_image(
                    args.prompt,
                    size,
                    self.base,
                    negative_prompt=args.negative_prompt,
                    seed=args.seed,
                )
                self.urls.append(result.url)
                if self.key:
                    RETRIES[key] = (
                        time.monotonic()
                        + min(240, int(self.config.get("signed_url_ttl_seconds", 300))),
                        result.url,
                    )
                    if len(RETRIES) > 256:
                        RETRIES.popitem(last=False)
            return self.urls[old:]
        finally:
            n = len(self.urls) - old
            logger.info(
                "Orchestration %s",
                f"Image completed source={source} request={self.name} image={self.config.get('model')} duration={time.monotonic() - start:.3f}s generated={n} success={n == args.count}",
            )

    async def standalone(self):
        try:
            args = ImageArgs(
                prompt=self.text,
                count=self.payload.get("n") or 1,
                seed=self.payload.get("seed"),
            )
        except ValueError as exc:
            raise HTTPException(400, "Invalid image prompt or count.") from exc
        if args.count > self.image.max_images:
            raise HTTPException(400, "Too many images requested.")
        await self.generate(args, "explicit_image_id")
        return self.urls

    async def execute(self):
        body = self.dispatcher.inject(self.mode)
        event(f"InternalTools injected model={self.name} mode={self.mode}")
        try:
            reply = await self.infer(self.name, body)
        except httpx.HTTPStatusError as exc:
            if (
                self.mode != "native"
                or self.image.invocation_mode != "automatic"
                or exc.response.status_code not in (400, 422)
            ):
                raise
            self.mode = "structured"
            event("InternalTools retry mode=structured")
            reply = await self.infer(self.name, self.dispatcher.inject(self.mode))
        choice = reply["choices"][0]
        msg = choice["message"]
        for key in ("reasoning", "reasoning_content"):
            msg.pop(key, None)
        if self.echoes_instructions(msg.get("content") or ""):
            raise HTTPException(502, "The model echoed tool instructions.")
        resume = await self.dispatcher.dispatch(choice, self.mode, event)
        if resume:
            calls, results = resume
            # One final text turn without internal grants. Preserve external tools.
            follow = deepcopy(self.payload)
            history = follow["messages"]
            if self.mode == "native":
                history.append({**msg, "tool_calls": calls})
                for c, result in zip(calls, results):
                    history.append(
                        dict(
                            role="tool",
                            tool_call_id=c["id"],
                            content=json.dumps(result),
                        )
                    )
            else:
                history.append(
                    dict(role="system", content="Image results: " + json.dumps(results))
                )
            history.append(
                dict(
                    role="system",
                    content="Finish the remaining work with these results. No further image calls.",
                )
            )
            try:
                final = await self.infer(self.name, follow)
                result = final["choices"][0]["message"]
                if any(
                    c.get("function", {}).get("name") in self.dispatcher.grants
                    for c in result.get("tool_calls") or []
                ) or "<generate_image" in (result.get("content") or ""):
                    raise ValueError()
                reply, msg = final, result
            except (
                httpx.HTTPError,
                RuntimeError,
                TimeoutError,
                ValueError,
                HTTPException,
                KeyError,
                IndexError,
            ):
                msg["content"] = "Could not resume text generation."
        if self.urls:
            content = msg.get("content") or ""
            msg["content"] = "\n".join(
                filter(None, [content, *(u for u in self.urls if u not in content)])
            )
        return reply
