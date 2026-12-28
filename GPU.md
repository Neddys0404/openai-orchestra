# Optional GPU leases

Orchestra runs independently by default. The optional listener coordinates one NVIDIA device (index 0) on Linux with a single inference scheduler. It does not execute jobs. Clients supply external tools through normal Chat Completions tool definitions and return results as tool messages. Vision inputs, including images returned by tools, still work.

## Upgrade and data preservation

Back up the private YAML before changing it. Remove the obsolete `image_generation` block, `routes.image_gen`, any other generation-only aliases, the old image-specific `prompt_refiner` and `dashboard_state.image_original`. Keep vision options, reasoning profiles, session data, user assets and model files. The gateway ignores the old `image_gen` alias. The old `gateway_images` volume is detached. Do not prune volumes or use `down -v`.

The public routes `POST /v1/images/generations` and `GET /v1/images/{image_name}` and dashboard routes `PUT /api/images` and `DELETE /api/images` have been removed. Existing signed links stop working. There is no forwarding or redirect. Use the original volume or output directory to recover media.

## Enable on a private host

Use one worker, one gateway replica and a persistent local state volume. Extra schedulers sharing the volume fail startup under an exclusive file lock. Do not start a second gateway with a different volume on the same GPU. Keep the host clock synchronized.

For a **new installation**, generate a dedicated secret once in the repository root. Do not reuse inference or dashboard credentials. Skip this step if already provisioned.

```bash
umask 077
mkdir -p .gpu-private
python3 - <<'PY'
from pathlib import Path
import secrets
with Path(".gpu-private/token").open("x") as f:
    f.write(secrets.token_urlsafe(48) + "\n")
PY
```

The overlay publishes only on host loopback by default. For a trusted independent container on the same machine, verify a reachable private host bridge address with `docker network inspect bridge`. This deployment uses the following Bash settings. Keep the existing dashboard binding and environment for your installation.

```bash
export ORCHESTRA_GPU_BIND=172.17.0.1
files=(-f docker-compose.yml.gpu -f compose.basalt.yaml -f compose.dashboard.yaml)
docker compose "${files[@]}" -f compose.gpu-lease.yaml up -d --build --no-deps ai-gateway
```

Check `GET /health` and pause new client submissions before replacing a running gateway. Wait for inference and outstanding leases to finish. Include the lease overlay on subsequent updates. For native use set `ORCHESTRA_GPU_TOKEN_FILE` and `ORCHESTRA_GPU_STATE` to a private token file and persistent directory. `ORCHESTRA_GPU_HOST` defaults to loopback. Omit the token file setting to disable the listener.

Restrict TCP 8091 to trusted client sources, including Docker forwarding rules (DOCKER-USER or the equivalent firewall chain). Deny other sources and keep backend ports private. The container listens on its internal interfaces, so restrict membership of its existing network too. Do not expose the management port through the public proxy. Plain HTTP is suitable only on a trusted isolated path. Across trust boundaries terminate TLS at a private reverse proxy, verify certificates, suppress authorization headers in logs and block direct backend access.

## Independent client

Set `GPU_COORDINATOR_URL=http://172.17.0.1:8091` and supply `GPU_COORDINATOR_TOKEN` from the same secret via a protected environment file or secret manager. The URL has no path suffix. Never paste credentials into logs. This host has a mode-0600 handoff file at `.gpu-private/mcp.env` with both settings. No shared Compose network or service dependency is needed. Verify reachability from the intended client network before enabling it.

Send `Authorization: Bearer <dedicated secret>` on each request. Use a fresh UUID per job. The token identifies the principal and the UUID identifies its reservation.

* PUT `/v1/gpu/leases/{job_uuid}` with JSON `{"required_mb":12288,"ttl_seconds":120}`. Use an integer from 1 through 16384 MiB. Only an empty 204 grants or renews. Retry 409 after five seconds with identical arguments. A lost response can be retried. Renew every 30 seconds for another 120 seconds. Check actual free VRAM before dispatch. Other applications can allocate at any time.
* DELETE the same path after the native job finishes. A matching release returns 204. An absent or stale lease returns 404. Do not reuse a released or expired UUID. SQLite persists grants and retired IDs across restarts. A rotated key cannot take over an outstanding lease.
* Use a four-second request timeout. Expect 401 for unauthorized requests, 422 for invalid input, 409 for contention or draining, and 503 for backend or telemetry failures. A failed drain cannot grant. The drain runs for at most 25 seconds and an unclaimed reservation expires after 45 seconds.

The scheduler holds admission through inference, Auto Compact, reviews and streaming. It releases admission when the turn ends, including a tool-call turn. The coordinator only unloads an idle managed loopback Basalt server through its API, checks its status and checks free memory again at grant. A resident unsupported GPU backend such as llama.cpp must become idle and unload through its normal lifecycle before a claim can succeed. Remote services are outside this scheduler. Mark actual CPU-only servers with `cpu_only: true` and use separate ports.

Health remains available. The short drain can reject new inference with 503. During a lease CPU-only inference can proceed. GPU turns, including intermediate queued or running tool results, receive 503 with `Retry-After: 5`. Retain the result and retry the turn without resubmitting the external job. Clients that stop on 503 should wait for completion and release before sending the result. Allow additional time for cold loading. Release or expiry permits lazy reload only after the free-memory check (default `ORCHESTRA_GPU_RELOAD_MB=15000` MiB). Size this for the largest managed model. If a native job outlives a lease the check may continue returning 503. The gateway never stops that job.

## Verification and rollback

Run `cd ai-gateway && ORCHESTRA_CONFIG=config_example.yaml python3 -m unittest discover -s tests` with the gateway dependencies installed. Check that port 8000 rejects lease requests and the private port rejects unauthenticated requests. Test claims only after checking for active users.

To disable coordination after all clients have stopped and reservations have cleared, recreate only the gateway using the same files without the lease overlay and with `--no-build --no-deps`. Keep the state volume. To roll back this deployment entirely, preserve any new YAML edits and restore the backup in place. On this host the saved overlay restores the old media mount. Run from the repository root.

```bash
cat .gpu-private/config.before.yaml > ai-gateway/config.yaml
docker tag openai-orchestra-ai-gateway:pre-lease openai-orchestra-ai-gateway:latest
ORCHESTRA_ADMIN_BIND="${ORCHESTRA_ADMIN_BIND:?Set the original private dashboard bind address}" docker compose -f docker-compose.yml.gpu -f compose.basalt.yaml -f .gpu-private/dashboard.before.yaml up -d --no-build --no-deps ai-gateway
curl -fsS http://127.0.0.1:8000/health
```
