"""Chat stages run inside one gateway admission. Internal calls bypass routing."""

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict
from copy import deepcopy
from typing import Annotated

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api.images import generate_image
from llm.eligibility import evaluate, observe
from llm.prompt_refiner import ImagePromptRefiner
from managers.router_manager import AUTO, STRUCTURED, settings, text_models

logger = logging.getLogger("api.openai")
Dimension = Annotated[int, Field(ge=64, le=4096, multiple_of=8)]


class ImageArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=8000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: Dimension | None = None
    height: Dimension | None = None
    count: int = Field(1, ge=1, le=8)
    seed: int | None = Field(None, ge=-1, le=2147483647)


TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": "Generate an original image or visual asset required for the user's request. Describe the scene in detail.",
        "parameters": ImageArgs.model_json_schema(),
    },
}
BLOCK = re.compile(r"<generate_image>(.*?)</generate_image>", re.S)
VISUAL = r"images?|illustrations?|photos?|pictures?|drawings?|logos?|textures?|artwork|pixel[- ]art|posters?|wallpapers?|icons?|portraits?|diagrams?|banners?|graphics?|visuals?|assets?|paintings?|renders?"
RENDER = r"draw|paint|sketch|illustrate|render"
NEGATIVE = re.compile(
    r"\b(?:do not|don't|never|without|avoid|no)\b.{0,60}\b(?:generate|generating|create|creating|draw|images?|artwork|pictures?)\b|\b(?:image|art|generation|diffusion) prompts?\b|\b(?:explain|describe|analyse|analyze|interpret|how (?:to|do|does))\b",
    re.I,
)
MIXED = re.compile(
    r"\b(?:html|web ?(?:site|page)|report|write|code|implement|essay|article|also|then|and (?:generate|create|build|design|make|draw|give|provide))\b",
    re.I,
)


def intent(text):
    """Conservative speech-act rules. Ambiguous requests stay with the LLM."""
    if re.search(
        r"\b(?:do not|don’t|don't|never|no|avoid)\b.{0,60}\b(?:generate|create|draw|images?|pictures?|artwork)\b",
        text,
        re.I,
    ):
        return "exclude"
    if re.search(
        r"\b(?:prompt|prompts) (?:for|to)\b|\b(?:image|logo|drawing|art|illustration|photo) (?:generation )?(?:prompt|generator|api|tutorial|description|caption|url|tag|component|placeholder|tool|function)\b",
        text,
        re.I,
    ):
        return "exclude"
    value = re.sub(
        r"^(?:(?:can|could|would|will) you |please |i(?:'d like| want| need) (?:you to )?)*",
        "",
        text.strip().lower(),
    )
    if re.search(
        r"\b(?:code|script|program|function|snippet|tutorial|example)\b.{0,80}\b(?:generat\w*|draw\w*|creat\w*|render\w*)\b"
        r"|\b(?:compare|difference between|discuss|how (?:can|would|should))\b",
        value,
    ) and not re.search(r"\band (?:then )?(?:generate|draw|create)\b", value):
        return "exclude"
    if re.match(rf"^(?:{RENDER}|generate|create|make|design)\b", value) and re.search(
        r"\b(?:and|then|also)\s+(?:explain|describe|list|tell|write|analyze|interpret)\b",
        value,
    ):
        return "mixed"
    if NEGATIVE.search(value) and not re.search(
        r"\band (?:generate|draw|create)\b", value
    ):
        return "exclude"
    if MIXED.search(value) or re.search(
        r"[.!?]\s+\w|\band (?:explain|describe|list|tell|include (?:a )?caption)\b",
        value,
    ):
        return "mixed"
    if re.match(
        rf"^(?:(?:{RENDER})\b|(?:make|generate|design|create|produce)\b[^.!?\n]{{0,70}}?\b(?:{VISUAL})\b)",
        value,
    ):
        return "direct"
    return "uncertain" if re.search(rf"\b(?:{VISUAL}|{RENDER})\b", value) else "text"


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
        r"`[^`]+`|https?://\S+|(?<!\S)\S*[/\\]\S+|\b\d+(?:\.\d+)?(?:%|\s?[A-Za-z]{1,3}\b)?|\b\w+_\w+|\b[a-z]+[A-Z]\w*|\b(?:never|not|without|except|don't)\b",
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
        self.manager, self.router, self.client = manager, router, client
        self.auto, self.image = settings(manager)
        self.config = manager.config.get("image_generation", {})
        self.payload = deepcopy(payload)
        self.messages = self.payload["messages"]
        self.last = self.messages[-1]
        self.parts = self.last.get("content") if self.last["role"] == "user" else None
        self.text = "\n".join(message_text(self.last)) if self.parts else ""
        self.user_text = next(
            (
                "\n".join(message_text(m))
                for m in reversed(self.messages)
                if m["role"] == "user"
            ),
            "",
        )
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
        self.direct = False
        self.image_only = False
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
        reply = await asyncio.wait_for(
            self.client.completion(
                endpoint, {**body, "model": name, "stream": False}, model.timeout
            ),
            model.timeout,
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
            visual = rf"\b(?:{VISUAL}|{RENDER})\b"
            if re.search(visual, self.text, re.I) and not re.search(
                visual, result, re.I
            ):
                raise ValueError("Missing visual requirements")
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
        cfg = self.image
        p = self.payload
        if self.dedicated:
            if not self.text.strip():
                raise HTTPException(400, "Image model requires a user description.")
            self.direct = True
            return
        enabled = self.config.get("enabled") and cfg.universal
        safe = (
            enabled
            and self.user_text.strip()
            and not any("<generate_image" in str(m) for m in self.messages)
            and not any(
                m["role"] in ("system", "developer")
                and re.search(
                    r"(?i)\b(?:do not|never|don't) (?:generate|create|draw) (?:any )?images?\b",
                    str(m.get("content")),
                )
                for m in self.messages
            )
            and (p.get("response_format") or {}).get("type", "text") == "text"
            and p.get("tool_choice") in (None, "auto")
            and not any(
                isinstance(t.get("function"), dict)
                and t["function"].get("name") == "generate_image"
                for t in p.get("tools") or []
                if isinstance(t, dict)
            )
        )
        kind = intent(self.user_text) if safe else "exclude"
        # Context-dependent turns need the execution model's full history. A
        # standalone classifier cannot prepare those prompts from one turn.
        standalone = (
            isinstance(self.parts, str)
            or isinstance(self.parts, list)
            and len(self.parts) == 1
        ) and all(m["role"] in ("system", "developer") for m in self.messages[:-1])
        if cfg.debug_logging:
            logger.info("Orchestration %s", f"image_intent={kind} request={self.name}")
        if (
            safe
            and self.text
            and cfg.intent_detection
            and standalone
            and not p.get("tools")
        ):
            if cfg.detection_model_id and kind in ("direct", "uncertain"):
                try:
                    label = await asyncio.wait_for(
                        self.internal(
                            cfg.detection_model_id,
                            "Reply IMAGE only for a standalone request to generate an original image. Reply TEXT for explanations, prompts, analysis, exclusions or mixed deliverables.",
                            self.text,
                            0,
                        ),
                        15,
                    )
                    kind = "direct" if label == "IMAGE" else "text"
                except Exception:
                    logger.info(
                        "Orchestration %s",
                        "Intent detector unavailable, using local rules",
                    )
            if kind == "direct":
                self.direct = True
                return
        explicit = re.search(
            rf"\b(?:{RENDER}|(?:generate|create|make|design)\b[^.!?\n]{{0,70}}?\b(?:{VISUAL}))\b",
            self.user_text,
            re.I,
        )
        forbidden = re.search(
            r"\b(?:do not|don’t|don't|never|avoid|no)\b.{0,40}\b(?:generate|create|draw|images?|pictures?)\b",
            self.user_text,
            re.I,
        )
        self.wants_image = bool(
            explicit
            and not forbidden
            and (kind != "exclude" or MIXED.search(self.user_text))
        )
        self.image_only = standalone and kind == "direct"
        self.check(self.name)
        p["model"] = self.name
        if self.alias:
            await self.compact()
        if (
            safe
            and (
                kind != "exclude"
                or self.wants_image
                and not re.search(
                    r"(?i)\b(?:code|prompt|script|function)\b", self.user_text
                )
            )
            and cfg.model_initiated
            and p.get("n") in (None, 1)
        ):
            self.mode = cfg.invocation_mode
            if self.mode == "automatic":
                self.mode = (
                    "native"
                    if self.manager.config["models"]
                    .get(self.name, {})
                    .get("supports_tools", True)
                    else "structured"
                )

    def inject(self, mode):
        body = deepcopy(self.payload)
        body.pop("stream_options", None)
        event(f"Image capability injected model={self.name} mode={mode}")
        existing = any(
            m["role"] == "system"
            and self.image.system_prompt in str(m.get("content", ""))
            for m in body["messages"]
        )
        instruction = (
            ("" if existing else self.image.system_prompt + "\n")
            + "Allowed sizes: "
            + ", ".join(self.config.get("allowed_sizes", ["1024x1024"]))
        )
        instruction += "\nThe gateway provides image generation. For actual images or required visual assets, use generate_image with a detailed image-only description preserving all visual requirements. Never search for other tools, check GPU availability, install diffusion models or use shell or Python to generate images. For discussion, analysis, code or prompt writing alone, answer in text."
        if mode == "native":
            body["tools"] = [*(body.get("tools") or []), TOOL]
        if mode == "structured" or self.image.invocation_mode == "automatic":
            instruction += "\n" + STRUCTURED
        # Keep the caller's instructions and their order intact. Some chat
        # templates accept only one leading system message.
        first = body["messages"][0]
        if first["role"] == "system" and isinstance(first.get("content"), str):
            first["content"] += "\n\n" + instruction
        else:
            body["messages"].insert(0, {"role": "system", "content": instruction})
        return body

    def echoes_instructions(self, text):
        # Avoid treating a short custom label as a substring ban on ordinary prose.
        prompt = self.image.system_prompt
        return (
            text.strip() == prompt
            or (len(prompt) >= 24 and prompt in text)
            or STRUCTURED in text
        )

    async def generate(self, args, source):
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
                f"image_detected=true source={source} request={self.name} image={self.config.get('model')} duration={time.monotonic() - start:.3f}s generated={n} success={n == args.count}",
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
        cfg = self.manager.config.get("prompt_refiner", {})
        if cfg.get("enabled") and not self.dedicated:
            try:
                name = self.router.resolve_model(cfg["model"])
                endpoint = await self.manager.get_endpoint(name)
                args.prompt = await ImagePromptRefiner(cfg, self.client).refine(
                    endpoint, self.text, self.manager.registry.get(name).timeout, name
                )
            except Exception as exc:
                if not cfg.get("fallback_to_original_prompt", True):
                    raise HTTPException(502, "Image prompt refinement failed.") from exc
        await self.generate(args, "intent")
        return self.urls

    async def execute(self):
        body = self.inject(self.mode)
        history_start = len(body["messages"])
        errors = []
        prefix = []
        for turn in range(self.image.max_images + 1):
            try:
                reply = await self.infer(self.name, body)
            except (httpx.HTTPError, RuntimeError, TimeoutError, ValueError) as exc:
                if turn:
                    errors.append("Could not resume text generation.")
                    break
                if (
                    not isinstance(exc, httpx.HTTPStatusError)
                    or self.mode != "native"
                    or self.image.invocation_mode != "automatic"
                    or exc.response.status_code not in (400, 422)
                ):
                    raise
                self.mode = "structured"
                body = self.inject(self.mode)
                history_start = len(body["messages"])
                reply = await self.infer(self.name, body)
            candidate = reply["choices"][0]["message"]
            if (
                not turn
                and self.wants_image
                and self.image.invocation_mode == "automatic"
                and self.mode == "native"
                and not candidate.get("tool_calls")
                and re.search(
                    r"(?i)(?:no|without|lack|cannot|can't|unable|don't have).{0,60}(?:tool|image generation|generate images)|(?:image generation|generate_image).{0,30}(?:unavailable|not available)",
                    candidate.get("content") or "",
                )
            ):
                event("Image native capability unavailable, retrying structured mode")
                self.mode = "structured"
                body = self.inject(self.mode)
                history_start = len(body["messages"])
                reply = await self.infer(self.name, body)
            choice = reply["choices"][0]
            msg = choice["message"]
            calls = msg.get("tool_calls") or []
            if not isinstance(calls, list) or not all(
                isinstance(c, dict) and isinstance(c.get("function"), dict)
                for c in calls
            ):
                raise HTTPException(502, "Malformed assistant tool calls.")
            internal = [
                c
                for c in calls
                if c.get("function", {}).get("name") == "generate_image"
            ]
            external = [c for c in calls if c not in internal]
            for field in ("reasoning", "reasoning_content"):
                reasoning = str(msg.get(field, ""))
                if "<generate_image" in reasoning or self.echoes_instructions(
                    reasoning
                ):
                    msg.pop(field, None)
            text = msg.get("content") or ""
            if not isinstance(text, str):
                raise HTTPException(502, "Unexpected assistant content.")
            if self.echoes_instructions(text):
                raise HTTPException(
                    502, "The model echoed internal image instructions."
                )
            # A command must occupy the assistant turn. Quoted examples,
            # Markdown, and surrounding prose are never executable.
            blocks = BLOCK.findall(text)
            remainder = BLOCK.sub("", text).strip()
            clean = remainder.split("<generate_image")[0].strip()
            if not internal and "<generate_image" not in text:
                if not turn:
                    return reply
                prefix.append(text)
                break
            if (
                blocks
                and not internal
                and remainder
                and "<generate_image" not in remainder
            ):
                msg["content"] = BLOCK.sub("[image invocation omitted]", text)
                choice.pop("logprobs", None)
                if not turn:
                    return reply
                prefix.append(msg["content"])
                break
            event(f"Image invocation received model={self.name} mode={self.mode}")
            prefix.append(clean)
            truncated = choice.get("finish_reason") in ("length", "content_filter")
            msg["content"] = clean
            for field in ("reasoning", "reasoning_content"):
                msg.pop(field, None)
            choice.pop("logprobs", None)
            if external:
                msg["tool_calls"] = external
            else:
                msg.pop("tool_calls", None)
                choice["finish_reason"] = "stop"
            if turn >= self.image.max_images or errors:
                errors.append("Additional image invocation blocked.")
                break
            try:
                if msg.get("role") != "assistant" or truncated:
                    raise ValueError()
                if internal and self.mode == "native" and "<generate_image" not in text:
                    raw = [c["function"]["arguments"] for c in internal]
                elif (
                    blocks
                    and not internal
                    and (
                        self.mode == "structured"
                        or self.image.invocation_mode == "automatic"
                    )
                    and not remainder
                ):
                    raw = blocks
                else:
                    raise ValueError()
                if len(raw) > self.image.max_images:
                    raise ValueError()
                args = [ImageArgs.model_validate_json(item) for item in raw]
                if sum(a.count for a in args) + len(self.urls) > self.image.max_images:
                    raise ValueError()
                results = [
                    await self.generate(
                        a, "model_tool_call" if internal else "structured"
                    )
                    for a in args
                ]
            except (
                ValueError,
                TypeError,
                KeyError,
                HTTPException,
                RuntimeError,
                OSError,
            ):
                event("Image invocation failed during validation or generation")
                errors.append(
                    "Image generation failed. Check the image arguments and backend."
                )
                results = [{"error": errors[-1]}] * max(1, len(internal))
            if external or self.image_only:
                break
            if internal and all(c.get("id") for c in internal):
                body["messages"].append(
                    {**msg, "role": "assistant", "tool_calls": internal}
                )
                for call, result in zip(internal, results):
                    body["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(result),
                        }
                    )
            else:
                if clean:
                    body["messages"].append({"role": "assistant", "content": clean})
                body["messages"].append(
                    {
                        "role": "system",
                        "content": "Image generation result: " + json.dumps(results),
                    }
                )
            if errors or len(self.urls) >= self.image.max_images:
                # Remove our capability instructions together with the tool.
                history = body["messages"][history_start:]
                body["messages"] = [*self.messages, *history]
                body["messages"].append(
                    {
                        "role": "system",
                        "content": "Finish remaining work with these results. Do not request more images or claim failed images succeeded.",
                    }
                )
                if self.mode == "native":
                    body["tools"] = body["tools"][:-1]
                    if not body["tools"]:
                        body.pop("tools")
                        body.pop("tool_choice", None)
                        body.pop("parallel_tool_calls", None)
        content = "\n".join(filter(None, prefix))
        msg["content"] = "\n".join(
            filter(
                None, [content, *errors, *(u for u in self.urls if u not in content)]
            )
        )
        return reply
