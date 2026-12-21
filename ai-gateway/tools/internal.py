"""Per-request tool grants. Only definitions offered in this turn can run."""

import re
import time
from copy import deepcopy
from typing import Annotated

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
        description="True if any steps remain after generation, including saving the image, editing files, calling tools or replying with text. False only for image alone.",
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


class RejectedCall(ValueError):
    """A safe pre-execution diagnostic. Never include raw model arguments."""

    def __init__(self, code, detail):
        self.code = code
        self.detail = detail
        super().__init__(detail)


def add_system_instruction(body, instruction):
    """Some templates only accept system instructions at the start."""
    history = body["messages"]
    first = history[0]
    if first["role"] != "system":
        history.insert(0, {"role": "system", "content": instruction})
    elif isinstance(first.get("content"), list):
        if not any(part.get("text") == instruction for part in first["content"]):
            first["content"].append({"type": "text", "text": instruction})
    else:
        content = first.get("content") or ""
        if instruction not in content:
            first["content"] = content + ("\n" if content else "") + instruction


VIEW_GENERATED = (
    "After each successful generation, call view_image once per new image to show the user, "
    "then continue any remaining work. Wait for the image result first. If view_image requires "
    "a local path, save the exact signed URL's PNG in the client workspace first and use its "
    "confirmed path. Never invent paths or regenerate for display. If preview is unavailable, continue."
)

SMALL_EDITS = (
    "Split large files into small, complete edits across turns. Send one section per tool call, "
    "wait for its result, then continue until the requested work is complete."
)


class GenerateImage:
    name = "generate_image"
    description = "Create new images from detailed visual prompts. Never use this function to inspect, open or download existing images."
    arguments = ImageArgs
    error = "Image generation failed while running the image backend."

    def enabled(self, ctx):
        return ctx.image.universal and available(ctx.config)

    def schema(self, ctx):
        schema = self.arguments.model_json_schema()
        schema["properties"]["count"]["maximum"] = ctx.image.max_images
        if ctx.payload.get("tools"):
            # Ask tool-capable models for a decision rather than suggesting
            # that an omitted boolean means the entire client task is done.
            schema["properties"]["continue_text"].pop("default", None)
            schema["required"].append("continue_text")
        return schema

    def instruction(self, ctx):
        if ctx.dispatcher.has_viewer:
            next_step = (
                "Set continue_text=true even for an image alone. " + VIEW_GENERATED
            )
        else:
            next_step = (
                "For an image alone set continue_text=false. Set continue_text=true whenever "
                "work remains, including saving files, building a website, using client tools or writing text."
            )
        return (
            "Reuse completed images in the conversation. Use client tools to inspect existing files. "
            + next_step
            + "\nAllowed sizes: "
            + ", ".join(ctx.config.get("allowed_sizes", ["1024x1024"]))
            + f". Maximum new images across ALL calls combined in this turn: {ctx.image.max_images}."
        )

    def validate(self, ctx, batch):
        total = sum(a.count for a in batch)
        limit = ctx.image.max_images
        if total > limit:
            raise RejectedCall(
                "image_limit",
                f"Requested {total} images across {len(batch)} calls. The per-request limit is {limit}.",
            )
        for args in batch:
            ctx.image_size(args)
        if len({a.prompt for a in batch}) != len(batch):
            raise RejectedCall(
                "duplicate_prompt", "The same image was requested more than once."
            )

    async def execute(self, ctx, args):
        return await ctx.generate(args, "internal_tool")

    def should_resume(self, ctx, args):
        if ctx.dispatcher.has_viewer:
            return True
        if "continue_text" in args.model_fields_set:
            return args.continue_text
        # Older templates can omit fields even when the schema requires them.
        # Give the model a chance to call client tools without replaying the job.
        return bool(ctx.payload.get("tools"))

    def format(self, result):
        return {"images": result}


REGISTRY = {tool.name: tool for tool in (GenerateImage(),)}


class Dispatcher:
    def __init__(self, ctx):
        self.ctx = ctx
        self.grants = {}
        self.has_viewer = False
        self.file_tools = False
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
                fn = t.get("function")
                if t.get("type") == "function" and isinstance(fn, dict):
                    self.has_viewer |= fn.get("name") == "view_image"
                    self.file_tools |= fn.get("name") in (
                        "edit_file",
                        "write_file",
                        "terminal",
                        "python",
                    )
                for item in (t, fn):
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        owned.add(item["name"])
        for name, tool in REGISTRY.items():
            if name not in owned and tool.enabled(ctx):
                self.grants[name] = tool

    def inject(self, mode, correction=None):
        body = deepcopy(self.ctx.payload)
        instructions = [self.ctx.image.system_prompt]
        if self.file_tools:
            instructions.append(SMALL_EDITS)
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
        if correction:
            instructions.append(
                f"The previous image request was rejected before execution. {correction.detail} "
                "Continue the original task. Check the conversation for completed assets. "
                "For inspection or other work use the existing files and client tools. "
                "Only submit a corrected image request if a NEW asset is still necessary."
            )
        for instruction in instructions:
            add_system_instruction(body, instruction)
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
        if external and choice.get("finish_reason") == "stop":
            choice["finish_reason"] = "tool_calls"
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
        try:
            if (
                msg.get("role") != "assistant"
                or finish not in ("stop", "tool_calls")
                or (calls and mode != "native")
            ):
                raise RejectedCall(
                    "incomplete_turn", "The model did not finish a valid tool turn."
                )
            parsed = self.validate_calls(internal, external)
            for name in dict.fromkeys(tool.name for tool, _ in parsed):
                log(f"InternalTools validated name={name}")
        except RejectedCall as exc:
            log(
                f"InternalTools rejected reason={exc.code} calls={len(internal)} client_calls={len(external)} detail={exc.detail}"
            )
            msg["content"] = (
                f"Image request failed validation. {exc.detail} No new image was generated."
            )
            return exc

        results = []
        resume = False
        try:
            for tool, args in parsed:
                results.append(tool.format(await tool.execute(self.ctx, args)))
                resume |= tool.should_resume(self.ctx, args)
        except (
            ValueError,
            TypeError,
            KeyError,
            HTTPException,
            RuntimeError,
            OSError,
        ) as exc:
            log(
                f"InternalTools execution failed error={type(exc).__name__} status={getattr(exc, 'status_code', None)}"
            )
            msg["content"] = (
                "Image generation timed out."
                if getattr(exc, "status_code", None) == 504
                else self.grants[internal[0]["function"]["name"]].error
            )
            return None
        log(
            f"InternalTools resume={resume and not external} client_calls={len(external)}"
        )
        if resume and not external:
            return internal, results

    def validate_calls(self, internal, external):
        # Scope IDs to this completion. A corrected turn may reuse an ID from a
        # rejected batch, which has never executed.
        ids = set()
        for call in internal + external:
            ident = call.get("id")
            if not isinstance(ident, str) or not ident:
                raise RejectedCall("missing_id", "A tool call was missing its ID.")
            if ident in ids:
                raise RejectedCall("duplicate_id", "Tool calls must have distinct IDs.")
            ids.add(ident)
        parsed = []
        batches = {}
        for call in internal:
            fn = call["function"]
            tool = self.grants[fn["name"]]
            if call.get("type") != "function" or not isinstance(
                fn.get("arguments"), str
            ):
                raise RejectedCall(
                    "invalid_call", "Expected a function call with JSON arguments."
                )
            try:
                args = tool.arguments.model_validate_json(fn["arguments"])
            except ValidationError as exc:
                # Unknown field names and the raw exception can contain user data.
                error = exc.errors(include_input=False, include_context=False)[0]
                field = next(iter(error["loc"]), None)
                if field in ("width", "height"):
                    raise RejectedCall(
                        "invalid_size",
                        "Use a configured width and height together or omit both.",
                    ) from exc
                if field in tool.arguments.model_fields:
                    raise RejectedCall(
                        "invalid_argument", f"Invalid or missing {field} argument."
                    ) from exc
                raise RejectedCall(
                    "invalid_arguments",
                    "Use valid JSON with only supported parameters.",
                ) from exc
            batches.setdefault(tool, []).append(args)
            parsed.append((tool, args))
        for tool, batch in batches.items():
            tool.validate(self.ctx, batch)
        return parsed
