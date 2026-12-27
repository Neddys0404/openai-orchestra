from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
import uuid
from contextlib import aclosing
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from api.auth import authorize
from api.images import ImageResult
from llm.client import UpstreamClient
from llm.orchestration import Chat
from managers.model_manager import model_manager
from managers.router_manager import LEGACY, RouterManager, profile_config, profiles_config
from managers.session_manager import SessionManager

from .models import ChatCompletionRequest, CompletionRequest

router = APIRouter()
client = UpstreamClient(model_manager.registry)
logger = logging.getLogger(__name__)
gateway_config = model_manager.config.get("gateway", {})
router_manager = RouterManager(
    model_manager.config.get("routes", {}),
    model_manager.registry,
    model_manager,
)
session_directory = Path(gateway_config.get("session_directory", "sessions"))
if not session_directory.is_absolute():
    session_directory = Path(__file__).parents[1] / session_directory
session_manager = SessionManager(
    str(session_directory), gateway_config.get("max_recent_messages", 20)
)


def _stream_content(chunk: bytes, buffer: bytes) -> tuple[bytes, list[str], bool]:
    buffer += chunk
    content: list[str] = []
    complete = False
    while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        payload = line.strip().removeprefix(b"data:").strip()
        if not line.strip().startswith(b"data:"):
            continue
        if payload == b"[DONE]":
            complete = True
            continue
        try:
            delta = json.loads(payload).get("choices", [{}])[0].get("delta", {})
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
        except (json.JSONDecodeError, IndexError, TypeError, AttributeError):
            continue
    return buffer, content, complete


async def _stream_response(
    endpoint: str,
    body: dict[str, Any],
    timeout: float,
    session_id: str | None,
    original_messages: list[dict[str, Any]],
    model_name: str,
):
    buffer = b""
    parts: list[str] = []
    completed = False
    async with aclosing(client.stream(endpoint, body, timeout)) as upstream:
        async for chunk in upstream:
            if session_id:
                buffer, content, done = _stream_content(chunk, buffer)
                parts.extend(content)
                completed = completed or done
            yield chunk
    if session_id and completed:
        await session_manager.save(
            session_id,
            original_messages + [{"role": "assistant", "content": "".join(parts)}],
        )


async def _admit():
    await model_manager._request_semaphore.acquire()
    try:
        await model_manager.acquire_request()
    except BaseException:
        model_manager._request_semaphore.release()
        raise


def _release(name):
    model_manager.release_request(name)
    model_manager._request_semaphore.release()


class ManagedStream(StreamingResponse):
    """Own admission even if sending the first response header fails."""

    def __init__(self, iterator, name, route, start=None):
        self.start = start
        super().__init__(
            iterator,
            media_type="text/event-stream",
            headers={"X-Model-Route": route, "Cache-Control": "no-cache"},
        )
        self.name = name

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.body_iterator.aclose()
            finally:
                _release(self.name)
                if self.start:
                    logger.info("Chat duration %.3fs", time.monotonic() - self.start)


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _image_stream_chunk(
    completion_id: str,
    model_name: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> str:
    return _sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def make_chat_completion_response(
    image: ImageResult | list[str], model_name: str, image_format: str = "markdown"
) -> dict[str, Any]:
    """Serialize one image or a batch of signed links."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": image.created
        if isinstance(image, ImageResult)
        else int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": _image_chat_content(image, image_format),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _image_chat_content(
    image: ImageResult | list[str], image_format: str, text: str = ""
) -> str:
    """Keep previews in portable assistant content, never in client tool arguments."""
    urls = [image.url] if isinstance(image, ImageResult) else image
    parts = [text] if text else []
    for index, url in enumerate(urls, 1):
        if image_format == "url":
            if url not in text:
                parts.append(url)
        elif not re.search(r"!\[[^\]\n]*\]\(" + re.escape(url) + r"\)", text):
            # Models sometimes echo the tool URL on its own line.
            parts = [line for line in parts if line.strip() != url]
            parts.append(f"![Generated image {index}]({url})")
    return "\n\n".join(parts)


def _inline_png(image: ImageResult):
    data = base64.b64encode(image.path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


async def _connected(request, work):
    """Cancel pre-response work on ASGI disconnect, draining cleanup before release."""
    task = asyncio.create_task(work)
    try:
        while not task.done():
            await asyncio.wait([task], timeout=0.25)
            if not task.done() and await request.is_disconnected():
                raise HTTPException(499, "Client disconnected")
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(task, return_exceptions=True)


async def _result(chat, session_id, original):
    if chat.dedicated:
        reply = make_chat_completion_response(
            await chat.standalone(), chat.name, chat.image_format
        )
    elif chat.mode:
        reply = await chat.execute()
        await chat.workflow.finish(reply)
        if chat.images:
            message = reply["choices"][0]["message"]
            message["content"] = _image_chat_content(
                [image.url for image in chat.images],
                # Some clients block remote Markdown embeds. Their viewer
                # handles the preview while the signed link remains usable.
                "url"
                if chat.dispatcher.has_viewer and chat.image_format == "inline"
                else chat.image_format,
                message.get("content") or "",
            )
    else:
        reply = await chat.infer(chat.name, chat.payload)
        await chat.workflow.finish(reply)
    if session_id:
        await session_manager.save(
            session_id, original + [c["message"] for c in reply["choices"]]
        )
    if chat.images:
        # Attach only after saving text history. Data URLs never enter model context.
        if chat.image_format == "inline":
            attachments = []
            for image in chat.images:
                try:
                    attachments.append(await asyncio.to_thread(_inline_png, image))
                except OSError:
                    logger.warning("Orchestration %s", "Image attachment read failed")
            if attachments:
                reply["choices"][0]["message"]["images"] = attachments
        logger.info(
            "Orchestration %s",
            f"Image response ready model={chat.name} images={len(chat.images)} stream={bool(chat.payload.get('stream'))}",
        )
    return reply


async def _buffered_stream(chat, session_id, original):
    # Never forward partial internal commands. Keep proxies alive during cold starts.
    task = asyncio.create_task(_result(chat, session_id, original))
    try:
        while not task.done():
            await asyncio.wait([task], timeout=5)
            if not task.done():
                yield ": working\n\n"
        reply = task.result()
        ident = reply.get("id") or "chatcmpl-" + uuid.uuid4().hex
        choice = reply["choices"][0]
        delta = choice["message"].copy()
        content = delta.pop("content", None) or ""
        images = delta.pop("images", None) or []
        if delta.get("tool_calls"):
            delta["tool_calls"] = [
                dict(call, index=i) for i, call in enumerate(delta["tool_calls"])
            ]
        yield _image_stream_chunk(ident, chat.name, delta)
        for i in range(0, len(content), 256):
            yield _image_stream_chunk(
                ident, chat.name, {"content": content[i : i + 256]}
            )
        for image in images:
            yield _image_stream_chunk(ident, chat.name, {"images": [image]})
        yield _image_stream_chunk(
            ident, chat.name, {}, choice.get("finish_reason") or "stop"
        )
        if (chat.payload.get("stream_options") or {}).get("include_usage"):
            yield _sse(
                {
                    "id": ident,
                    "model": chat.name,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "choices": [],
                    "usage": reply.get("usage"),
                }
            )
    except Exception as exc:
        yield _sse(
            {
                "error": {
                    "type": "server_error",
                    "message": exc.detail
                    if isinstance(exc, HTTPException)
                    else "Chat or image generation failed.",
                }
            }
        )
    finally:
        if not task.done():
            task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(task, return_exceptions=True)
    yield "data: [DONE]\n\n"


@router.post("/chat/completions")
async def chat_completions(request: Request, response: Response):
    authorize(request)
    start = time.monotonic()
    try:
        body = ChatCompletionRequest(**await request.json())
        payload = body.model_dump(exclude_unset=True)
        payload.pop("image_response_format", None)
        original = payload["messages"]
        for message in original:
            # Some clients replay our output-only attachments with tool results.
            if message["role"] == "assistant" and isinstance(
                message.get("images"), list
            ):
                if any(
                    isinstance(part, dict)
                    and isinstance(part.get("image_url"), dict)
                    and str(part["image_url"].get("url", "")).startswith(
                        "data:image/png;base64,"
                    )
                    for part in message["images"]
                ):
                    message.pop("images")
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(400, "Invalid chat request.") from error
    await _admit()
    streaming = False
    model_name = None
    try:
        if await request.is_disconnected():
            raise HTTPException(499, "Client disconnected")
        session_id = request.headers.get("x-session-id")
        if session_id:
            payload["messages"] = await session_manager.context(session_id, original)
        chat = Chat(
            model_manager,
            router_manager,
            client,
            payload,
            request,
            body.image_response_format,
        )
        await _connected(request, chat.prepare())
        model_name = chat.name
        if chat.dedicated:
            route = "image_gen"
        elif chat.profile and chat.profile != "auto":
            route = quote(chat.profile, safe=" ._-")
        else:
            route = "auto_compact" if chat.alias else "explicit"
        display = router_manager.resolve_display(payload.get("model"))
        label = f"{route} ({display})" if display and display != route else route
        logger.info("Selected %s via %s", model_name, label)
        response.headers["X-Model-Route"] = route
        if body.stream:
            if chat.dedicated or chat.mode or chat.workflow.buffer:
                iterator = _buffered_stream(chat, session_id, original)
            else:
                model = model_manager.registry.get(model_name)
                model.prepare(chat.payload)
                endpoint = await _connected(
                    request, model_manager.get_endpoint(model_name)
                )
                iterator = _stream_response(
                    endpoint,
                    chat.payload,
                    model.timeout,
                    session_id,
                    original,
                    model_name,
                )
            response = ManagedStream(iterator, model_name, route, start)
            streaming = True
            return response
        return await _connected(request, _result(chat, session_id, original))
    except TimeoutError as error:
        raise HTTPException(504, "Inference timed out.") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except httpx.HTTPStatusError as error:
        raise HTTPException(
            status_code=error.response.status_code, detail=error.response.text
        ) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502, detail=f"Upstream request failed: {error}"
        ) from error
    finally:
        if not streaming:
            _release(model_name)
            logger.info("Chat duration %.3fs", time.monotonic() - start)


@router.post("/completions")
async def completions(request: Request):
    """Proxy the OpenAI text-completions API used by editor autocomplete clients.

    Text completions have no chat messages to classify, so callers must select a
    configured model explicitly (for example, ``model: \"coder\"``).
    """
    authorize(request)
    try:
        body_obj = await request.json()
        body = CompletionRequest(**body_obj)
        model_name = body.model
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    await _admit()
    streaming = False
    try:
        endpoint = await model_manager.get_endpoint(model_name)
        timeout = model_manager.registry.get(model_name).timeout

        payload = body_obj.copy()

        payload.update(body.model_dump(exclude_unset=True))

        if body.stream:
            model_manager.registry.get(model_name).prepare(payload)
            response = ManagedStream(
                client.stream_text_completion(endpoint, payload, timeout),
                model_name,
                "explicit",
            )
            streaming = True
            return response
        return await client.text_completion(endpoint, payload, timeout)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except httpx.HTTPStatusError as error:
        raise HTTPException(
            status_code=error.response.status_code, detail=error.response.text
        ) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502, detail=f"Upstream request failed: {error}"
        ) from error
    finally:
        if not streaming:
            _release(model_name)


@router.get("/models")
async def list_models(request: Request):
    authorize(request)
    models = [
        {"id": name, "object": "model", "owned_by": "ai-gateway"}
        for name in model_manager.registry.names()
        if name not in ("auto", "gateway")
    ]
    image_config = model_manager.config.get("image_generation", {})
    image_model = image_config.get("model")
    image_ids = [image_model]
    aliases = image_config.get("aliases", [])
    if isinstance(aliases, list):
        image_ids.extend(aliases)
    # A named auto mode owns its name: the pipeline must serve it, not the image
    # route. Only advertise image IDs that no auto-mode profile shadows.
    profiles = set(profiles_config(model_manager))
    if image_config.get("enabled"):
        for image_id in image_ids:
            if (
                isinstance(image_id, str)
                and image_id
                and image_id not in profiles
                and not any(model["id"] == image_id for model in models)
            ):
                models.append(
                    {"id": image_id, "object": "model", "owned_by": "ai-gateway-image"}
                )

    models.append({"id": "auto", "object": "model", "owned_by": "ai-gateway"})
    # Named auto modes are complete pipelines selectable by their name, so
    # advertise them like any other client-facing model ID. Broken profiles
    # would fail at request time, so skip anything profile_config() rejects.
    known = {model["id"] for model in models}
    registered = set(model_manager.registry.names())
    for profile in profiles_config(model_manager):
        if profile in LEGACY or profile in known:
            continue
        try:
            config = profile_config(model_manager, profile)
        except Exception:
            continue
        # A profile pointing at an unregistered model would fail every request.
        if config.execution_model_id not in registered or (
            config.compaction_model_id
            and config.compaction_model_id not in registered
        ):
            continue
        models.append({"id": profile, "object": "model", "owned_by": "ai-gateway"})
        known.add(profile)
    return {"object": "list", "data": models}
