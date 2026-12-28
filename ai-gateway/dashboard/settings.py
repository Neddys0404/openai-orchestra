"""Validated dashboard settings. Only explicitly editable fields reach the browser."""

import hashlib
import hmac
import json
import os
import re
import tempfile
from pathlib import Path


def state_directory():
    return Path(
        os.getenv(
            "ORCHESTRA_STATE_DIR", Path(__file__).resolve().parents[1] / ".dashboard"
        )
    )


def write_json(path, data):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()


def restore_key(manager, directory):
    path = directory / "credential.json"
    if path.exists():
        digest = json.loads(path.read_text())["digest"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise RuntimeError("Invalid saved API key digest")
        manager.api_digest = digest


def rotate_key(control, secret, admin):
    if not isinstance(secret, str) or not re.fullmatch(r"[!-~]{24,256}", secret):
        raise ValueError("Use 24–256 printable ASCII characters without spaces.")
    manager = control.manager
    digest = fingerprint(secret)
    if (
        hmac.compare_digest(secret.encode(), admin.encode())
        or (
            manager.coordinator
            and hmac.compare_digest(
                manager.coordinator.auth, b"Bearer " + secret.encode()
            )
        )
        or digest == manager.api_digest
        or secret == manager.config["gateway"].get("api_key")
    ):
        raise ValueError(
            "Choose a new client key distinct from the existing credentials."
        )
    write_json(control.state_dir / "credential.json", {"digest": digest})
    manager.api_digest = digest
    control.events.add("Client API key rotated")
