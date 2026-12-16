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

    async def stream(self, endpoint, payload, timeout, path="/chat/completions"):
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
            message = (
                f"Upstream HTTP {error.response.status_code}"
                if isinstance(error, httpx.HTTPStatusError)
                else "Upstream stream failed"
            )
            if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 400:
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
