from __future__ import annotations

import hmac

from fastapi import HTTPException, Request

from dashboard.settings import fingerprint
from managers.model_manager import model_manager


def authorize(request: Request) -> None:
    gateway_config = model_manager.config.get("gateway", {})
    api_key = gateway_config.get("api_key")
    authorization = request.headers.get("authorization", "")
    if not authorization and request.headers.get("x-api-key") and request.scope.get("path") == "/v1/messages":
        authorization = "Bearer " + request.headers["x-api-key"]
    if model_manager.api_digest:
        if not authorization.startswith("Bearer ") or not hmac.compare_digest(
            fingerprint(authorization[7:]), model_manager.api_digest
        ):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return
    expected = f"Bearer {api_key}" if isinstance(api_key, str) else ""
    if api_key and not hmac.compare_digest(authorization.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid API key")
