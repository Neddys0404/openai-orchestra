"""Per-request tool grants. Only definitions offered in this turn can run."""

import re
import time
from copy import deepcopy
from typing import Annotated

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from managers.router_manager import STRUCTURED
from tools.image_tools import ImageGenerator

Dimension = Annotated[int, Field(ge=64, le=4096, multiple_of=8)]


class ImageArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=8000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: Dimension | None = None
    height: Dimension | None = None
    count: int = Field(1, ge=1, le=8)
    seed: int | None = Field(None, ge=-1, le=2147483647)
    continue_text: bool = Field(
        False,
        description="Set true if the user also needs text or further work after generation.",
    )


def available(config):
    if not config.get("enabled") or not config.get("model"):
        return False
    try:
        ImageGenerator(config).validate_configuration()
        return True
    except (OSError, ValueError, RuntimeError, TypeError):
        return False


def compatibility(model, mode):
    if model.get("supports_tools") is False:
        return "unsupported" if mode == "native" else "structured"
    return "native" if mode == "automatic" else mode


class GenerateImage:
    name = "generate_image"
    description = "Generate actual images. Describe subjects, composition, style, lighting and constraints in detail."
    arguments = ImageArgs
    error = "Image generation failed. Check arguments and backend availability."

    def enabled(self, ctx):
        return ctx.image.universal and available(ctx.config)

    def schema(self, ctx):
        schema = self.arguments.model_json_schema()
        schema["properties"]["count"]["maximum"] = ctx.image.max_images
        return schema

    def instruction(self, ctx):
        return (
            ctx.image.system_prompt
            + "\nAllowed sizes: "
            + ", ".join(ctx.config.get("allowed_sizes", ["1024x1024"]))
            + f". Maximum images: {ctx.image.max_images}. For image alone omit continue_text. Set continue_text=true only if the user also requests written work."
        )

    def validate(self, ctx, batch):
        if sum(a.count for a in batch) > ctx.image.max_images:
            raise ValueError()
        for args in batch:
            ctx.image_size(args)
        if len({a.prompt for a in batch}) != len(batch):
            raise ValueError()

    async def execute(self, ctx, args):
        return await ctx.generate(args, "internal_tool")

    def format(self, result):
        return {"images": result}


REGISTRY = {tool.name: tool for tool in (GenerateImage(),)}


class Dispatcher:
    def __init__(self, ctx):
        self.ctx = ctx
        self.grants = {}
        self.ids = set()
        p = ctx.payload
        if (
            p.get("tool_choice") not in (None, "auto")
            or p.get("n") not in (None, 1)
            or (p.get("response_format") or {}).get("type", "text") != "text"
            or p.get("functions")
            or p.get("function_call")
        ):
            return
        owned = set()
        for t in p.get("tools") or []:
            if isinstance(t, dict):
                for item in (t, t.get("function")):
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        owned.add(item["name"])
        for name, tool in REGISTRY.items():
            if name not in owned and tool.enabled(ctx):
                self.grants[name] = tool

    def inject(self, mode):
        body = deepcopy(self.ctx.payload)
        instructions = []
        for name, tool in self.grants.items():
            instructions.append(tool.instruction(self.ctx))
            if mode == "native":
                body["tools"] = [
                    *(body.get("tools") or []),
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": tool.description,
                            "parameters": tool.schema(self.ctx),
                        },
                    },
                ]
            else:
                instructions.append(STRUCTURED)
        first = body["messages"][0]
        if first["role"] != "system" or not isinstance(first.get("content"), str):
            first = {"role": "system", "content": ""}
            body["messages"].insert(0, first)
        for instruction in instructions:
            if instruction not in first["content"]:
                existing = self.ctx.image.system_prompt
                if existing in first["content"]:
                    instruction = instruction.removeprefix(existing).strip()
                first["content"] += ("\n" if first["content"] else "") + instruction
        return body

    async def dispatch(self, choice, mode, log):
        start = time.monotonic()
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        text = msg.get("content") or ""
        if not isinstance(text, str) or not isinstance(calls, list):
            raise HTTPException(502, "Invalid assistant response.")
        internal, external = [], []
        for call in calls:
            if not isinstance(call, dict):
                raise HTTPException(502, "Malformed tool call.")
            fn = call.get("function")
            if isinstance(fn, dict) and not isinstance(fn.get("name"), str):
                raise HTTPException(502, "Invalid tool name.")
            if not isinstance(fn, dict) or fn.get("name") not in self.grants:
                external.append(call)
            else:
                internal.append(call)
        if mode == "structured" and not calls:
            for name in self.grants:
                tag = f"<{name}>"
                if tag not in text:
                    continue
                block = re.fullmatch(rf"<{name}>(.*?)</{name}>", text.strip(), re.S)
                msg["content"] = None
                choice.pop("logprobs", None)
                if not block:
                    if text.strip().startswith(tag):
                        raise HTTPException(502, "Malformed internal tool request.")
                    msg["content"] = "[image invocation omitted]"
                    return None
                internal = [
                    dict(
                        id="structured",
                        type="function",
                        function=dict(name=name, arguments=block[1]),
                    )
                ]
        if not internal:
            return None
        if self.ctx.image.debug_logging:
            log(f"InternalTools mode={mode} external={len(external)}")
        log(
            f"InternalTools received count={len(internal)} detection={time.monotonic() - start:.6f}s"
        )
        finish = choice.get("finish_reason")
        msg.pop("tool_calls", None)
        choice.pop("logprobs", None)
        if external:
            msg["tool_calls"] = external
        else:
            choice["finish_reason"] = "stop"
        results = []
        resume = False
        batches = {}
        try:
            if (
                msg.get("role") != "assistant"
                or finish not in ("stop", "tool_calls")
                or (calls and mode != "native")
            ):
                raise ValueError()
            for c in internal + external:
                ident = c.get("id")
                if not isinstance(ident, str) or not ident or ident in self.ids:
                    raise ValueError()
                self.ids.add(ident)
            parsed = []
            for c in internal:
                fn = c["function"]
                tool = self.grants[fn["name"]]
                if c.get("type") != "function" or not isinstance(
                    fn.get("arguments"), str
                ):
                    raise ValueError()
                args = tool.arguments.model_validate_json(fn["arguments"])
                batches.setdefault(tool, []).append(args)
                parsed.append((tool, args))
            for tool, batch in batches.items():
                tool.validate(self.ctx, batch)
                log(f"InternalTools validated name={tool.name}")
            for tool, args in parsed:
                results.append(tool.format(await tool.execute(self.ctx, args)))
                resume |= args.continue_text
        except (
            ValueError,
            TypeError,
            KeyError,
            HTTPException,
            RuntimeError,
            OSError,
        ) as exc:
            log(f"InternalTools failed error={type(exc).__name__}")
            msg["content"] = (
                "Image generation timed out."
                if getattr(exc, "status_code", None) == 504
                else self.grants[internal[0]["function"]["name"]].error
            )
            return None
        if resume and not external:
            return internal, results
