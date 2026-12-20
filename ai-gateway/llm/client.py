import json
import httpx


class UpstreamClient:
    def __init__(self, registry=None):
        self.registry = registry

    def _prepare(self, payload):
        if self.registry is None:
            return payload, {}
        model = self.registry.get(payload["model"])
        return model.prepare(payload), model.headers()

    async def completion(self, endpoint, payload, timeout, path="/chat/completions"):
        if payload.get("stream"):
            return await collect_turn(
                self.stream(endpoint, payload, timeout, path, raise_status=True)
            )
        body, headers = self._prepare(payload)
        async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
            response = await client.post(endpoint + path, json=body)
            response.raise_for_status()
            data = response.json()
            if body["model"] != payload["model"]:
                data["model"] = payload["model"]
            return data

    def text_completion(self, endpoint, payload, timeout):
        return self.completion(endpoint, payload, timeout, "/completions")

    def stream_text_completion(self, endpoint, payload, timeout):
        return self.stream(endpoint, payload, timeout, "/completions")

    async def stream(
        self,
        endpoint,
        payload,
        timeout,
        path="/chat/completions",
        *,
        raise_status=False,
    ):
        body, headers = self._prepare(payload)
        done = False
        error_type = "server_error"
        try:
            async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
                async with client.stream(
                    "POST", endpoint + path, json=body
                ) as response:
                    if response.is_error:
                        await response.aread()
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            value = line[5:].strip()
                            if value == "[DONE]":
                                done = True
                            elif body["model"] != payload["model"]:
                                try:
                                    obj = json.loads(value)
                                except ValueError:
                                    pass
                                else:
                                    if isinstance(obj, dict) and "model" in obj:
                                        obj["model"] = payload["model"]
                                        line = "data: " + json.dumps(obj)
                        yield (line + "\n").encode()
            if done:
                return
            message = "Upstream stream ended before [DONE]"
        except httpx.HTTPError as error:
            if done:
                return
            if raise_status and isinstance(error, httpx.HTTPStatusError):
                raise
            message = (
                f"Upstream HTTP {error.response.status_code}"
                if isinstance(error, httpx.HTTPStatusError)
                else "Upstream stream failed"
            )
            if (
                isinstance(error, httpx.HTTPStatusError)
                and error.response.status_code == 400
            ):
                try:
                    detail = error.response.json()["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    detail = None
                if isinstance(detail, str) and detail.strip():
                    message += ": " + detail[:1024]
                error_type = "invalid_request_error"
        yield (
            "data: "
            + json.dumps({"error": {"type": error_type, "message": message}})
            + "\n\ndata: [DONE]\n\n"
        ).encode()


async def collect_turn(stream):
    """UpstreamClient.stream emits complete SSE lines. Commit only at DONE."""
    from contextlib import aclosing

    calls = {}
    ids = {}
    msg = {"role": "assistant", "content": ""}
    reply = {}
    finish = None
    async with aclosing(stream):
        async for line in stream:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                if not finish:
                    break
                if calls:
                    if sorted(calls) != list(range(len(calls))) or len(ids) != len(
                        calls
                    ):
                        raise ValueError("Incomplete tool calls")
                    msg["tool_calls"] = [calls[i] for i in sorted(calls)]
                reply["choices"] = [dict(index=0, message=msg, finish_reason=finish)]
                return reply
            chunk = json.loads(value)
            if "error" in chunk:
                raise ValueError("Upstream stream failed")
            for key in ("id", "created", "model", "usage", "timings"):
                if key in chunk:
                    reply[key] = chunk[key]
            for choice in chunk.get("choices", []):
                if finish or choice.get("index", 0) != 0:
                    raise ValueError("Unexpected stream choice")
                delta = choice.get("delta") or {}
                if delta.get("role", "assistant") != "assistant":
                    raise ValueError("Unexpected role")
                msg["content"] += delta.get("content") or ""
                for part in delta.get("tool_calls") or []:
                    ident = part.get("id")
                    i = part.get("index", ids.get(ident))
                    if (
                        type(i) is not int
                        or i < 0
                        or part.get("type", "function") != "function"
                    ):
                        raise ValueError("Invalid tool delta")
                    call = calls.setdefault(
                        i, dict(type="function", function=dict(name="", arguments=""))
                    )
                    if ident:
                        if (
                            ids.setdefault(ident, i) != i
                            or call.setdefault("id", ident) != ident
                        ):
                            raise ValueError("Conflicting tool IDs")
                    for field in ("name", "arguments"):
                        call["function"][field] += (part.get("function") or {}).get(
                            field
                        ) or ""
                finish = choice.get("finish_reason")
    raise ValueError("Incomplete upstream stream")
