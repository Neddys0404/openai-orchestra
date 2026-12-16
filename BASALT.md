# Basalt with Qwen4 on Linux

One Orchestra worker serializes chat, legacy completions and image generation. The registry infers `llama.cpp` for an existing startup command and `remote` for an endpoint alone. Basalt is optional. A managed entry gets one process group and one private v2 JSON file on first use. The gateway checks root `/health` and the authenticated `/v1/status` model rows (the same list as `/v1/models`), including alias, loaded, loading and asleep fields. Listing models never starts a server.

A stream holds the request lock and queue slot through completion or disconnect. Switching stops nonpersistent processes before launching a replacement. The idle monitor checks every five seconds. Reserve persistence for CPU classifiers on separate ports. A persistent Basalt server reserves the GPU and blocks other managed launches. Image generation releases all owned processes, including persistent classifiers. An external server remains the operator's responsibility.

## Install the tested release

Use Linux x86-64 with AVX2, Blackwell SM 12.0, R580 or newer and CUDA 13 with cuBLAS. Ubuntu 24.04 meets the archive's glibc 2.38 and GCC 13 runtime minimums. Ubuntu 22.04 needs a container or source build. Leave system RAM for offloaded experts and GPU headroom for KV, context and other workloads. Use an SSD for Qwen4's n-gram table. Check [platforms](https://github.com/jesdga95/basalt/blob/v0.8.0/docs/platforms.md) for other architectures.

With [uv](https://docs.astral.sh/uv/getting-started/installation/) on PATH, run as the service account. Choose a fresh installation directory. The locked server environment needs Python 3.12 or later.

```bash
export BASALT_ROOT="$HOME/basalt-0.8.0"
mkdir "$BASALT_ROOT"
(
  set -e
  cd "$BASALT_ROOT"
  curl -fL https://github.com/jesdga95/basalt/releases/download/v0.8.0/basalt-v0.8.0-linux-x64.tar.gz -o release.tgz
  echo 'f398fc998b1d54136c400684607c6e0ee2bb2c4169f179c700976c7da0da85bd  release.tgz' | sha256sum -c -
  tar xzf release.tgz --strip-components=1
  uv sync --frozen --python 3.12
  bin/basalt doctor
)
```

For a source installation with CUDA 13 development tools, CMake 3.30+, Ninja and GCC 13+, use `git clone --branch v0.8.0 --depth 1 https://github.com/jesdga95/basalt "$BASALT_ROOT"` in place of the archive step, then `(cd "$BASALT_ROOT" && cmake --workflow --preset release && bin/basalt doctor)`.

From the Orchestra checkout, skip the download if the file exists.

```bash
export PACK="$PWD/models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
test -s "$PACK" || uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir "$(dirname "$PACK")"
test -r "$PACK" && ls -lh "$PACK"
(cd "$BASALT_ROOT" && .venv/bin/python -c 'from tools.model_file import verify_all; import sys; bad=verify_all(sys.argv[1]); print("Failed sections", bad); sys.exit(bool(bad))' "$PACK")
```

## Upgrade and validate

Record the current commit with `git rev-parse HEAD`, back up the private YAML outside the checkout with restricted permissions, then `git pull --ff-only origin main`. No migration is needed. From the checkout, test before changing a service. The hardware test uses a temporary configuration and loopback port and needs the GPU free. Append the llama-server executable and a GGUF path to test switching both ways.

```bash
cd ai-gateway
test -x .venv/bin/python || uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
ORCHESTRA_CONFIG=config_example.yaml .venv/bin/python -m unittest discover -s tests
.venv/bin/python -m tests.hardware_smoke "$BASALT_ROOT" "$PACK"
```

Merge the entry into your existing YAML. Replace the example paths with absolute host paths for native use. The paths shown work in the optional container. Keep existing classifier labels, other routes and gateway authentication. If a public ID also names a route, the chat router resolves that route first.

```yaml
models:
  qwen4-basalt:
    engine: basalt
    endpoint: http://127.0.0.1:8010/v1
    upstream_model: qwen4
    startup_timeout: 300
    timeout: 600
    idle_timeout_seconds: 600
    persistent: false
    # api_key_env: BASALT_KEY
    # defaults: {reasoning_effort: none}
    basalt:
      executable: /opt/basalt/bin/basalt
      working_directory: /opt/basalt
      model_path: /models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt
      host: 127.0.0.1
      port: 8010
      gpu: 0
      kv: int8
      max_context: 8192
      env: {}
      extra_args: []
      model_options: {}
      server_options: {}
routes:
  coder:
    model: qwen4-basalt
    keywords: [code, firmware, esp32, stm32, python, docker]
```

- Explicit request fields override `defaults`. Omitted sampling fields use the engine defaults. Qwen4 accepts `none`, `low`, `medium`, `high` and `max` (medium maps to high, max to xhigh). Use `none` for short checks. Reasoning consumes the output budget. Tools, schemas, thinking and image parts pass through. Set `model_options: {vision: dynamic}` for image input on a compatible pack. Basalt validates native features. Use one choice per request.
- Use native hyphenated keys in [advanced settings](https://github.com/jesdga95/basalt/blob/v0.8.0/docs/configuration/index.md). Use strings for environment values and individual argument tokens. Avoid duplicate settings. Orchestra owns idle shutdown. The optional model credential is read from the environment and passed via a private key file. Bind managed servers to loopback.
- For an existing single-model v2 file use `basalt.config_file` instead of generated model/server fields. Match the alias and binding. A trusted top-level `start_command` overrides generation entirely and must handle its own configuration and authentication. Prefer an argv list. Legacy strings run in a shell.
- For external Basalt keep `engine: basalt`, endpoint, alias and optional key, omitting both the nested block and command. It must already be loaded. Use `engine: remote` for generic OpenAI endpoints.
- Run `ORCHESTRA_CONFIG=/absolute/path/to/staged.yaml .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000` with `AI_GATEWAY_API_KEY` exported, or schedule a restart of the existing service after validation. To roll back, restore the saved config and restart. For a code rollback deploy the recorded commit in a separate checkout.

## Optional Docker deployment

Use NVIDIA Container Toolkit, BuildKit and Compose with GPU support. From the repo root with the edited `ai-gateway/config.yaml` mounted, run the following. The overlay selects the pinned build stage, keeps the read-only model mount and uses writable container temporary storage. CPU and regular GPU builds skip Basalt.

```bash
docker compose -f docker-compose.yml.gpu -f compose.basalt.yaml build
docker compose -f docker-compose.yml.gpu -f compose.basalt.yaml run --rm ai-gateway /opt/basalt/bin/basalt doctor
docker compose -f docker-compose.yml.gpu -f compose.basalt.yaml up -d
```

## API checks and diagnostics

```bash
base=http://127.0.0.1:8000
auth="Authorization: Bearer $AI_GATEWAY_API_KEY"
curl -fsS "$base/health"
curl -fsS -H "$auth" "$base/v1/models"
curl -N -H "$auth" -H 'Content-Type: application/json' "$base/v1/chat/completions" -d '{"model":"qwen4-basalt","stream":true,"reasoning_effort":"none","messages":[{"role":"user","content":"Reply ready"}]}'
curl -sS -H "$auth" -H 'Content-Type: application/json' "$base/v1/chat/completions" -d '{"model":"auto","messages":[{"role":"user","content":"Implement an STM32 FreeRTOS task."}]}'
curl -sS -H "$auth" -H 'Content-Type: application/json' "$base/v1/completions" -d '{"model":"qwen4-basalt","prompt":"Hello","max_tokens":8}'
uv run --no-project --with openai python - <<'PY'
import os
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["AI_GATEWAY_API_KEY"])
print(client.chat.completions.create(model="qwen4-basalt", reasoning_effort="none",
    messages=[{"role":"user","content":"Reply ready"}]))
PY
```

Health reports last observed state, ownership, progress, PID, idle and startup seconds and last failure. Inspect service stderr and Basalt's reported engine log on startup errors. Check `ss -ltnp`, `nvidia-smi`, `free -h`, `ldconfig -p | grep cublas` and `"$BASALT_ROOT/bin/basalt" doctor`. Check the alias in `curl -sS http://127.0.0.1:8010/v1/status` with upstream authorization if configured. Reduce context or free memory on allocation failures.

For comparisons, use equivalent packs and report quantization differences. Fix context, prompt, token budget, temperature, top-p and thinking. Run one cold request then several warm streams per backend. Measure elapsed time to first nonempty content delta and to completion using a monotonic clock. Record server prompt and generation rates from timing fields or engine logs. Sample GPU memory with `nvidia-smi --query-gpu=memory.used --format=csv -lms 200` and available RAM with `vmstat 1`. Compare peak changes against idle baselines. Time unload from the stop log to port closure and memory recovery.
