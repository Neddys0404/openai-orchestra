# OpenAI Orchestra

OpenAI Orchestra gives clients one OpenAI-compatible API for local **llama.cpp**, local **Basalt** and **remote** models. Clients can choose a model directly or use Auto Compact Mode with up to 16 optional reasoning layers before a fixed execution model. Orchestra starts managed servers on demand, queues requests and releases GPU resources when switching models.

[Quick start](#quick-start) · [Dashboard](#model-dashboard) · [Engine selection](#choose-an-engine-in-configyaml) · [Auto Compact](#auto-compact-mode-and-migration) · [Vision compaction](#image-descriptions-for-auto) · [Reasoning layers](#reasoning-layers) · [Reasoning profiles](#multiple-auto-modes-reasoning-profiles) · [Workflow reviews](#tool-workflow-and-verification) · [Routing](#switch-engines-without-changing-clients) · [Both Basalt variants](#run-both-basalt-variants) · [Basalt installation](#install-basalt-and-qwen4) · [API](#use-the-api) · [Optional GPU leases](#optional-gpu-leases) · [Docker](#docker) · [Services](#persistent-services) · [Troubleshooting](#troubleshooting)

## Quick start

Run the commands from the repository root in Bash unless noted. Use Python 3.10+ with venv support. You only need the runtimes for the engines you use. For a remote-only installation, skip local model downloads.

```bash
python3 -m venv ai-gateway/.venv
ai-gateway/.venv/bin/python -m pip install -r ai-gateway/requirements.txt
test -e ai-gateway/config.yaml || cp ai-gateway/config_example.yaml ai-gateway/config.yaml
export AI_GATEWAY_API_KEY="$(ai-gateway/.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

**Edit `ai-gateway/config.yaml` before starting.** The [full template](ai-gateway/config_example.yaml) includes example host paths. See [GPU coordination and migration](GPU.md) for upgrades.

Start one worker. Keep the same API key available to your client. The command runs in the foreground.

```bash
(cd ai-gateway && .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000)
```

Point clients at `http://127.0.0.1:8000/v1`. Interactive API documentation is at [localhost:8000/docs](http://127.0.0.1:8000/docs). To try a separate configuration, export `ORCHESTRA_CONFIG` with its absolute path before launching. Restart the worker after changing YAML. Multiple workers would compete for the same ports and GPU.

## Model dashboard

Orchestra can host an administration website on **port 8080** alongside the OpenAI API on **port 8000**. The dashboard uses its own private key and shares the gateway's model manager and request queue. It is disabled until a dashboard key is configured. Keep the listener on loopback, a private VPN address or behind a TLS proxy. Do not expose it directly to the public internet.

### Enable the website

From the checkout root, prepare a dedicated key. Store it in a password manager. The browser only holds it in memory until you reload or sign out.

```bash
mkdir -p models/downloads
test -e .dashboard-key || (umask 077 && python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > .dashboard-key)
cat .dashboard-key
```

For **Docker**, use the dashboard overlay with your choice of engine build. These commands include Basalt. Omit `-f compose.basalt.yaml` for the ordinary GPU image, or use `-f docker-compose.yml.cpuonly -f compose.dashboard.yaml` for CPU. Keep the existing gateway API key and YAML.

```bash
files=(-f docker-compose.yml.gpu -f compose.basalt.yaml -f compose.dashboard.yaml)
docker compose "${files[@]}" config -q
docker compose "${files[@]}" up -d --build
```

By default, open [the dashboard](http://127.0.0.1:8080) on the server or use `ssh -L 8080:127.0.0.1:8080 user@server` from your workstation. To serve other devices over a VPN, set `ORCHESTRA_ADMIN_BIND` to the server's private VPN IPv4 address before running Compose and browse to that address on port 8080. Use the same overlays and address for future upgrades.

**Upgrading an existing dashboard?** Back up your private YAML and any container-only data first. Recreate the service with the updated dashboard overlay using the command above. Restarting the old container leaves its previous mounts in place.

| Host path or volume | Container path | Dashboard access |
| --- | --- | --- |
| `./ai-gateway/config.yaml` | `/app/config.yaml` | Read and write for settings and profile migration |
| `./models` | `/models` | Read-only model library |
| `./models/downloads` | `/models/downloads` | Read and write for Hugging Face downloads |
| `dashboard_state`, `gateway_sessions` | `/app/.dashboard`, `/app/sessions` | Persistent named volumes |

Create `models/downloads` as the host user who should own the downloads. When Docker runs as root, new download directories and files inherit their parent’s owner and group.

For **native** use, export these variables before the quick-start command or set absolute paths in your service environment.

```bash
export ORCHESTRA_DASHBOARD_KEY_FILE="$PWD/.dashboard-key"
export ORCHESTRA_MODELS_DIR="$PWD/models"
export ORCHESTRA_DASHBOARD_HOST=127.0.0.1
export ORCHESTRA_DASHBOARD_PORT=8080
```

Alternatively, supply `ORCHESTRA_DASHBOARD_KEY` directly in a private service environment. The key must differ from your client API key and contain at least 16 characters. The file setting takes precedence. Native private state defaults to `ai-gateway/.dashboard`. Override with `ORCHESTRA_STATE_DIR`. If the runtime binaries are outside PATH, add a top-level block to `config.yaml` with the correct absolute paths.

```yaml
dashboard:
  llama_executable: /opt/llama.cpp/build/bin/llama-server
  basalt_executable: /opt/basalt/bin/basalt
  basalt_directory: /opt/basalt
```

### Switch models and edit launch parameters

1. Select an **API model ID** in Launch settings. Existing IDs must be managed local models on `localhost` or `127.0.0.1` with an explicit port. The classifier is editable like other local models. **Rename** unloads the model and updates references, including Auto Compact and routes. Update clients that directly use the old ID. External servers stay outside launch control.
2. Choose **Inference engine** for that ID, then use **Model file** or search the **Model library**. Both lists follow your engine choice. llama.cpp lists standalone GGUF files and complete shard sets. The Basalt variants filter packs by the pinned releases’ chat architectures and known quantization markers. Unrecognized Basalt metadata stays hidden. The engine checks tensor compatibility and memory at load time. Switching between Basalt variants keeps a compatible file selected.
3. Adjust context length, idle timeout and engine parameters. GGUF supports GPU layers, CPU threads, batch size and an optional adjacent `mmproj*.gguf`. Basalt supports GPU index, KV format and dynamic vision. Advanced settings also supply sampling defaults. Explicit API request values take priority. Changing files builds a new profile. Review the settings before saving, especially if the YAML uses custom engine flags.
4. **Save** unloads the selected managed server and applies the new profile on next request. **Save & load** also starts the engine immediately and restores the previous definition if startup fails. Changes wait for active requests and streams. The square stop button unloads the selected managed process. **Restore original** reverts to the profile before the first edit.

Model settings, Auto Compact and reasoning profiles write directly to the active YAML file. The first launch migrates existing dashboard profiles from JSON. The `dashboard_state` section records restore points, dashboard-created IDs, profile display names and the rotated key digest. Back up the file before upgrading. Rewritten YAML sections may lose comments. Restart after manual edits before saving from the dashboard. Docker single-file mounts are updated in place, so use the dashboard as the sole writer while it runs.

### Add IDs and keep a model loaded

Choose a file and its launch settings, then click **Add ID**. Enter a unique public name such as `qwen4-code`. New IDs appear in `GET /v1/models` immediately and can be selected directly by clients. They use a free internal loopback port in the range 18100–18199. Existing routes stay unchanged.

### Delete a model ID

1. Open **Overview → Launch settings** and select the **API model ID**.
2. Click **Delete ID** and confirm the name. This works for managed local models defined in YAML or added through the dashboard.
3. If the dashboard lists dependencies, reassign them before retrying. Check Auto Compact and route aliases. For example, select and save a different compaction model before deleting the current one.

The gateway waits for active requests to finish, unloads the managed server and removes the ID from `/v1/models` and `config.yaml`. It also removes the saved launch settings, restore point and any route with the same name that points to that ID. Update clients that use the deleted ID.

**Model files stay on disk.** You can register the weights again with **Add ID**. To free memory while keeping the ID, use the square stop button. To revert launch edits for a YAML-defined ID, use **Restore original**.

### Keep a model loaded

Enable **Keep model loaded** and click **Save & load** to keep that ID in memory beyond the idle timeout. **Save** alone waits for the first request. A pinned GPU model can block other GPU launches. Use the square stop button to free memory or turn off persistence and save. GPU leases and shutdown still release pinned models. Persistence saves the setting across restarts and weights load on demand.

### Settings

Expand **Gateway API key** independently on **Settings**. Collapsing a section keeps edits in the form. Save each section before leaving the page.

Auto Compact settings and reasoning layers live on the dedicated **Reasoning** page. See [Multiple reasoning profiles](#multiple-auto-modes-reasoning-profiles) for named profiles with per-role reasoning layers.

**Gateway API key** controls API clients on port 8000. Generate a random key or enter and confirm 24–256 printable ASCII characters without spaces. Copy it to your password manager before clicking **Change API key**. The previous key stops working for new requests immediately. The dashboard key, upstream credentials and YAML stay unchanged.

The dashboard stores only a SHA-256 digest in `credential.json` in the private state directory. It takes priority over the environment and YAML. If a client key is lost, sign in with the dashboard key and generate a replacement. Keep the same state volume mounted on upgrades. Removing that volume reactivates the configured fallback key.

### Downloads and logs

Paste an HTTPS Hugging Face file URL containing `/blob/` or `/resolve/` into **Download model**. Supported files end in `.gguf` or `.basalt`. Add each shard of a split model separately. For gated weights, obtain access first and supply a read-only `HF_TOKEN` in the service environment. Only download weights from sources you trust.

The server queues up to 12 jobs and transfers one file at a time into `models/downloads/<owner>/<repo>/<revision>/…`. You can close the tab, sign in again and inspect **Downloads** or cancel an active job. Incomplete files stay out of the library. The gateway checks the format signature and length, and verifies a SHA-256 hash when Hugging Face supplies one. Existing files are never overwritten. Transfers survive browser closure but do not resume across a gateway restart.

**Logs** shows the latest 300 gateway lifecycle, routing and download events with search and pause. It refreshes every two seconds. For verbose engine stderr use the service logs. Live job history and log entries reset when the gateway restarts.

## Choose an engine in config.yaml

Set **`models.<public-id>.engine`** for each model. You can mix engines in one file. The request's `model` field selects a public ID or chat route. The gateway uses `upstream_model` when talking to the server, defaulting to the public ID.

| What you want | Engine | How Orchestra connects |
| --- | --- | --- |
| Load a local GGUF | `llama.cpp` | Launches `start_command` if the endpoint is unavailable |
| Load NemoChonk EXL3 | `basalt-abliter8` | [Use the fork](#run-both-basalt-variants) with its own binary and the shared model directory |
| Load a local Qwen4 pack | `basalt` | Generates a private v2 config from the nested `basalt` block and runs `basalt serve` |
| Use an existing OpenAI-compatible server | `remote` | Connects to `endpoint` without launching a process |
| Use an existing Basalt server | `basalt` | Omit the nested block and `start_command`. The alias must already be loaded |

Existing entries without `engine` use `llama.cpp` when a startup command is present and `remote` otherwise. Always declare Basalt explicitly. A remote entry cannot have a startup command.

### Minimal remote-only example

If you already have an OpenAI-compatible server on port 8080, this is a complete configuration for explicit requests. Replace the upstream ID with one returned by that server's `GET /v1/models`. Send `"model":"remote-chat"` to Orchestra. The server must be reachable from the gateway.

```yaml
gateway:
  api_key_env: AI_GATEWAY_API_KEY
  require_api_key: true
models:
  remote-chat:
    engine: remote
    endpoint: http://127.0.0.1:8080/v1
    upstream_model: my-hosted-model
```

### Complete mixed-engine example

Replace the paths, remote address and remote model ID with your own. Remove unused entries and update any routes that refer to them. Use a separate port for each server, include `/v1` in each endpoint and match the launch address and port. Set `REMOTE_API_KEY` in the gateway environment if using the authenticated remote entry.

```yaml
gateway:
  api_key_env: AI_GATEWAY_API_KEY
  require_api_key: true
  request_timeout: 600
  max_chat_body_mib: 64
  idle_timeout_seconds: 600
  max_concurrent_requests: 10

auto_compact:
  enabled: true
  compaction_model_id: classifier
  execution_model_id: local-chat
  image_to_text: false
  layers: []
  min_prompt_tokens: 2048
  min_reduction_percent: 20
  policy: adaptive
  temperature: 0.1
  timeout_seconds: 60
  fallback_to_original: true
  debug_logging: false
  # system_prompt: "Override prompts/compact.txt here."

models:
  classifier:
    cpu_only: true
    engine: llama.cpp
    endpoint: http://127.0.0.1:9000/v1
    persistent: true
    start_command:
      - /opt/llama.cpp/build/bin/llama-server
      - -m
      - /srv/models/classifier.gguf
      - --host
      - 127.0.0.1
      - --port
      - "9000"
      - -ngl
      - "0"

  local-chat:
    engine: llama.cpp
    endpoint: http://127.0.0.1:8001/v1
    start_command: ["/opt/llama.cpp/build/bin/llama-server", "-m", "/srv/models/chat.gguf", "--host", "127.0.0.1", "--port", "8001", "-c", "8192"]

  qwen4-basalt:
    engine: basalt
    endpoint: http://127.0.0.1:8010/v1
    upstream_model: qwen4
    startup_timeout: 300
    timeout: 600
    idle_timeout_seconds: 300
    persistent: false
    defaults: {reasoning_effort: none}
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
      model_options: {fit-max-tokens: true}
      server_options: {}

  remote-chat:
    engine: remote
    endpoint: https://inference.example.org/v1
    upstream_model: my-hosted-model
    api_key_env: REMOTE_API_KEY
    health_path: /models

routes:
  chat:
    model: local-chat
  coder:
    model: qwen4-basalt
```

For a single model, set both Auto Compact IDs to its registered ID. Set `enabled: false` to skip compaction.

For **llama.cpp**, install [llama-server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) or use the supplied Docker builds. Prefer a list of strings for `start_command`. Use absolute paths in lists because the shell does not expand `~` or `$HOME`. Legacy string commands run in a shell. Keep the server in the foreground.

For **remote servers**, the default health probe appends `/models` to the endpoint. Set `health_path` if your provider uses another path under that endpoint. A model's `api_key_env` supplies upstream bearer authentication independently of the gateway key. Omit it for unauthenticated servers.

### Switch engines without changing clients

In the example, a chat request with `"model":"coder"` uses Basalt. Change only **`routes.coder.model`** and restart the gateway to switch that route.

| Value of `routes.coder.model` | Destination for `coder` |
| --- | --- |
| `qwen4-basalt` | Basalt with upstream alias `qwen4` |
| `local-chat` | Local llama.cpp server |
| `remote-chat` | Remote server with upstream ID `my-hosted-model` |

To switch **per request** without restarting, send `local-chat`, `qwen4-basalt` or `remote-chat` directly. Use distinct names for routes and models because chat resolves route names first. Legacy text completions require a registry ID directly.

### Auto Compact Mode and migration

Chat requests using `auto`, `gateway` or no model go to `execution_model_id`. For an eligible final user turn, only its text goes to `compaction_model_id` first. Both fields take registered IDs. Dashboard **Reasoning → Auto Compact Mode** lists local and remote text models. Set `text_generation: false` on incompatible entries. Changes persist in the YAML `auto_compact` section.

Legacy routing settings are accepted on startup. Set both IDs explicitly before upgrading if the destination matters. In their absence, Orchestra uses `routes.chat.model` or the first registered non-classifier model for execution and the old `gateway.classifier_model` or execution model for compaction. Remove unused classifier labels, timeouts, route keywords. Route names still work as explicit aliases. The supplied [compaction prompt](ai-gateway/prompts/compact.txt) can be edited in Settings or overridden with `auto_compact.system_prompt`.

#### Compaction cost controls

Existing YAML values take precedence. For the new defaults on an upgraded gateway, open **Reasoning → Auto Compact Mode** and save the following values.

| Setting | Default | Behavior |
| --- | --- | --- |
| Minimum Input Tokens for Compaction | 2048 | Counts estimated user and assistant text, including history. Set to 0 to remove this threshold. |
| Minimum Token Reduction | 20% | Keep the original if the rewritten text saves less. This check happens after inference. |
| Compaction Policy | Adaptive | Estimate the time saved before starting the compactor. |
| Compaction timeout | 60 seconds | Covers startup and inference. |

**Always** attempts eligible requests at or above the threshold. **When Loaded** checks readiness without starting a model. **Adaptive** compares the cost of loading, switching and rewriting with the time saved processing fewer input tokens. It favors keeping the execution model resident. It uses recent in-process measurements where available, including prompt processing rates reported by the backend, and conservative estimates otherwise. It may skip even long requests. Use Always to measure a new compactor on representative input, then switch back to Adaptive. Estimates reset on restart.

Only the final user text is eligible for rewriting. Prior turns, tools, tool results, system and developer messages and attachments stay intact. Code-like turns and multiple text parts bypass rewriting. The reduction percentage applies to the rewritten text. Failed or invalid compaction falls back to the original unless `fallback_to_original: false`. A remote compactor receives user text. Check **Logs** for decisions, timing, reduction and fallback reasons. Skipping text compaction avoids the rewrite call. Image descriptions can still start the compactor.

### Image descriptions for auto

Enable **Vision** on the compactor model (Basalt requires a compatible pack with `model_options.vision: dynamic`, llama.cpp requires a matching projector). In **Reasoning → Auto Compact Mode**, enable **Describe attached images** (`auto_compact.image_to_text: true`, default off). Only explicit `auto` requests use this feature. It operates independently of text compaction and its threshold.

After optional text compaction, the gateway sends user and tool images, including replayed history, to the configured compactor. Remote compactors receive the images. Each distinct image URL costs one additional call per request, with the compaction timeout per image. The gateway replaces images in the working copy with detailed descriptions. Layers see the latest user text and descriptions. Execution sees the converted history too. Descriptions can miss details. For direct pixel analysis select a vision model explicitly. If description fails, fallback retains the original image for execution, which requires vision support. Disable fallback for an explicit 502 instead.

To verify the setup, send a screenshot as an OpenAI `image_url` content part with `"model": "auto"`. Look for `Vision compaction completed` in **Logs** before `Auto layer 1` when layers are configured. The description has a 2,048-token output limit. Increase `auto_compact.timeout_seconds` if a cold start plus image processing exceeds the timeout. For dense screenshots, verify exact numbers and labels against the original.

### Reasoning layers

Open **Reasoning → Auto Compact Mode → Reasoning layers** (a dedicated page in the dashboard navigation). Choose **0–16** layers, expand each row, then set its name, registered text model ID and system prompt. Save profile settings to write the ordered list to `config.yaml`. Reducing the count and saving removes the trailing layers. Zero is the default and keeps the existing workflow.

For example, add this list inside the existing `auto_compact` section, replacing `layers: []`. Substitute your own model IDs. The planner proposes an approach, the reviewer checks it, and the execution model answers.

```yaml
  layers:
    - name: Planner
      model_id: local-chat
      system_prompt: "Identify constraints and propose a short implementation plan. Do not execute it."
      temperature: 0.2
      max_tokens: 512
      timeout_seconds: 120
    - name: Reviewer
      model_id: local-chat
      system_prompt: "Check the plan against the request. Recommend corrections and acceptance tests."
      temperature: 0.1
      top_p: 0.9
```

**Latency warning.** Earlier advice accumulates in the context window. Keep briefs short and leave room for the final answer. Each layer adds a sequential inference call before the first response token. Switching model IDs between the compactor, layers and execution model can drastically increase latency when weights must be unloaded and reloaded. Start with one layer using the execution model. Check **Logs** for `Auto layer` timings and failures.

- Only an explicit `"model": "auto"` (or a named reasoning profile — see below) chat turn ending in user text runs layers. A successfully described image counts as text, so image-only user turns can run layers too. Direct IDs, `gateway`, omitted model IDs and turns ending in tool results bypass layers.
- Layers run after the compaction decision, even when compaction is disabled or skipped. Each receives the current user text (compacted if accepted) and all earlier advice. Remote layers see this text, including code and any image descriptions from that turn. Layers receive no raw images, prior chat history or client tools.
- Advice is appended to the current user message for execution. It does not replace the request, enter stored session history or stream separately. The execution model retains control of tool calls.
- Defaults are temperature `0.2`, `max_tokens: 1024` and `timeout_seconds: 120` per layer including startup. **Advanced parameters** supports `top_p`, `top_k`, `frequency_penalty`, `presence_penalty` and `seed`. Leave fields blank to inherit backend defaults. Support varies by engine.
- With `fallback_to_original: true`, a failed, empty or truncated layer is skipped and successful advice is retained. Set it to `false` to stop with HTTP 502 on a layer failure. Renaming a model updates layer references. Reassign referenced layers before deleting a model.

#### Example presets

Try the three-layer [balanced](reasoning-presets/balanced.yaml), [quality](reasoning-presets/quality.yaml) or [speed](reasoning-presets/speed.yaml) preset, or use [five-layer review](reasoning-presets/review-five.yaml) to separate research planning and future improvements. These are starting points. Replace `fast` and `coder` with registered text model IDs. Merge the settings into your existing `auto_compact` section, keeping your custom compaction prompt.

Initial reasoning layers run before execution. Enable [workflow reviews](#tool-workflow-and-verification) for automatic checks during and after execution. For a separate check of a completed answer, use the [manual verification prompt](reasoning-presets/verify-answer.txt) in a fresh chat with the request, response and supporting evidence.

### Tool workflow and verification

In **Reasoning**, select an auto mode, open **Tool workflow and verification**, then **Save mode settings**. Each switch is independent and defaults to off. Only explicit `auto` and named modes with one response choice use these features. A new mode copies the saved default settings. Existing named modes without workflow keys keep the features off.

For example, merge these fields into the selected mode's mapping under `auto_compact`. Use your registered text model IDs. The example keeps milestone reviews on the last layer's model and selects a separate verifier.

```yaml
persist_brief: true
review_milestones: true
milestone_model_id: null
verify_final: true
verifier_model_id: fast
correction_attempts: 1
review_timeout_seconds: 180
```

- **Keep the brief** carries the last successful layer's advice into subsequent tool returns without rerunning the initial layers. Put the consolidating reviewer last. With no successful layer there is no brief to retain. Keep the same mode, credentials, user message and tool call IDs across requests. Clients using `X-Session-ID` should keep it stable and unique per conversation. Without a session ID, replay the original user content. A new user turn starts a new plan.
- **Review milestones** runs once per request ending in client tool results, including research, edits, tests and errors. The reviewer gets the last layer's criteria when configured and provides next steps. It defaults to that layer's model or the execution model. The gateway uses tool returns as checkpoints, so a long task may trigger many reviews.
- **Verify final text** checks a completed plain-text draft in a separate model call. By default this uses the execution model. Choose a different verifier for a second model's assessment. Pending tool calls, refusals, truncated turns and structured response formats bypass verification. The execution model can revise the text zero, one or two times. Each revision is checked again. A rejected draft at the limit is marked unverified. Reviews and corrections never dispatch tools or change files. They cannot prove that tests ran or inspect rendered pixels.

**Context and privacy.** The in-memory brief cache holds up to 256 pending call entries for up to one hour, with lazy eviction. Restarting the process or changing the mode settings invalidates reuse. Review models can receive up to 12,000 characters of the request, 6,000 of the brief, the last 2,000 characters of each of six recent tool results, up to three image descriptions and the draft. Remote reviewers receive that data outside the gateway. Reviewers have no independent browser or filesystem access.

**Latency and fallback.** Brief retention and final verification buffer streaming responses and send keepalives while waiting. Model switching and rechecking corrections can add significant time. The review timeout applies per call. With fallback enabled, a failed milestone is skipped and a failed verifier leaves the original answer available. With fallback disabled, review failures return HTTP 502 or a stream error. Check **Logs** for `Workflow brief restored`, `Workflow milestone`, `Workflow revision requested` and `Workflow verified`. Treat a missing verification event as unconfirmed.

### Multiple auto modes (reasoning profiles)

Different roles benefit from different reasoning steps. Instead of one `auto` mode, you can define any number of **auto modes** (reasoning profiles), each with its own name, compaction settings, execution model and reasoning layers. Singular model IDs stay explicit: they answer directly with no compaction and no layers. Clients select an auto mode by sending its name as the chat model ID:

```json
{"model": "Software Engineer", "messages": [{"role": "user", "content": "Refactor this module"}]}
```

Manage modes on the dashboard **Reasoning** page: the mode cards show each pipeline at a glance (compaction → layers → execution), and selecting one opens its editor. Create new modes, rename them (the built-in `auto` can be renamed too — its settings move to the new name and `auto` falls back to engine defaults), set a friendly display name, or delete them. Renaming a mode changes the ID clients must send.

A new mode starts as a copy of the saved `auto` settings, including its layers. Editing a copy leaves the original unchanged. The dashboard saves the new ID and optional display name together. Ordinary route aliases do not create mode cards.

Selecting a card opens its editor. To run that pipeline, send the **mode ID** printed on the card in the client's `model` field. The display name is a label. Check the gateway log or the `X-Model-Route` response header for the selected ID on both streaming and non-streaming chat requests. The built-in default reports `auto_compact` and direct models report `explicit`.

In `config.yaml`, named profiles are nested sections inside `auto_compact`. The flat top-level keys remain the default `auto` profile, so existing configurations keep working unchanged:

```yaml
auto_compact:
  # Default profile (flat keys): used by "auto", "gateway" and omitted model IDs.
  compaction_model_id: classifier
  execution_model_id: local-chat
  layers: []
  # Named profiles: each is a complete set of Auto Compact settings.
  Software Engineer:
    compaction_model_id: classifier
    execution_model_id: coder
    min_prompt_tokens: 2048
    min_reduction_percent: 20
    policy: adaptive
    fallback_to_original: true
    layers:
      - name: Architect
        model_id: coder
        system_prompt: "Identify constraints and propose a short implementation plan. Do not execute it."
        temperature: 0.2
      - name: Reviewer
        model_id: coder
        system_prompt: "Check the plan against the request. Recommend corrections and acceptance tests."
        temperature: 0.1
  General Advisor:
    compaction_model_id: classifier
    execution_model_id: local-chat
    layers:
      - name: Analyst
        model_id: local-chat
        system_prompt: "Clarify intent and list relevant entities. Do not solve the task."
```

Rules:

- Profile names must differ from every model ID and route name. They may contain letters, digits, spaces, dots, underscores and hyphens (1–64 characters).
- A named profile behaves exactly like `auto`: compaction decision, optional vision compaction, then its own layers, then execution. The legacy `gateway` alias and omitted model IDs still use the default profile.
- A route whose name matches a profile is resolved as that profile (profiles take precedence over route aliases with the same name). Choose distinct names to avoid ambiguity.
- Renaming a model ID updates references inside every profile. Deleting a model ID is blocked while any profile references it.
- Invalid profile settings (unknown model IDs, bad layers) fail that request with HTTP 400/502 rather than affecting other profiles.

### Lifecycle and resource management

- Discovery does not load weights. A managed Basalt launch checks root `/health` and the alias, loading, loaded and asleep fields in `/v1/status`. A successful HTTP status alone is insufficient.
- `startup_timeout` limits model startup. `timeout` sets the upstream request timeout and defaults to `gateway.request_timeout`. Timeouts are in seconds.
- The chat and completion semaphore limits admitted requests. One shared lock serializes inference. Streams retain the lock through completion or disconnect.
- A new managed launch stops other nonpersistent servers first. Idle checks run every five seconds. Per-model `idle_timeout_seconds` overrides the gateway setting. Graceful shutdown stops owned process groups. Externally started servers remain under operator control.
- Set `cpu_only: true` for a CPU compactor on a separate port to hide CUDA devices and avoid evicting the GPU model on launch. Set `persistent: true` to keep it warm. Persistent GPU models can prevent another model from fitting. A persistent Basalt process blocks other managed answer-model launches. Explicit CPU-only servers stay running. CPU-only jobs keep them loaded.

## Run both Basalt variants

| Dashboard engine | Engine ID | Pinned Linux x64 runtime | Installation |
| --- | --- | --- | --- |
| Basalt (Original) | `basalt` | [jesdga95 v0.8.0](https://github.com/jesdga95/basalt/tree/v0.8.0) | `/opt/basalt` |
| Basalt (Abliter8 Fork) | `basalt-abliter8` | [abliter8-ai v0.10.0-abliter8.3](https://github.com/abliter8-ai/basalt/tree/v0.10.0-abliter8.3) | `/opt/basalt-abliter8` |

Choose one Compose overlay. Use `compose.basalt.yaml` for original only, `compose.abliter8.yaml` for fork only or `compose.both-basalt.yaml` for both. Keep any existing dashboard bindings, private GPU lease overlay and secrets. For a combined installation run

```bash
files=(-f docker-compose.yml.gpu -f compose.both-basalt.yaml -f compose.dashboard.yaml)
docker compose "${files[@]}" build ai-gateway
docker compose "${files[@]}" run --rm ai-gateway /opt/basalt/bin/basalt doctor
docker compose "${files[@]}" run --rm ai-gateway /opt/basalt-abliter8/bin/basalt doctor
docker compose "${files[@]}" up -d --no-build --wait
```

Each build stage verifies its own release SHA-256 and installs its own locked Python environment. To update one variant, change only its archive URL and verified checksum in `Dockerfile.gpu`, then rebuild the selected target and run both checks. Recreating the shared gateway interrupts requests. Both engines read the same `/models` mount. Each managed process gets a private configuration, and the fork uses a separate home for caches. For native installs follow the [fork release guide](https://github.com/abliter8-ai/basalt/blob/v0.10.0-abliter8.3/docs/install.md) in a separate directory. Set `dashboard.abliter8_executable` and `dashboard.abliter8_directory` for a custom installation. The original keys remain unchanged.

### NemoChonk with Abliter8

Select an existing **API model ID** such as `fast`, choose **Basalt (Abliter8 Fork)**, then select the NemoChonk pack. Choose FP8, disable vision, and start at 8192. Under **Advanced parameters**, a speculative window of 6 verifies up to five drafts. Set 0 to disable drafting. Blank controls use engine defaults. Use **Save & load** to switch runtimes while keeping the same client ID and port. Only add another ID if you want a separate configuration. Stop a pinned GPU model before starting another. Saving persists the engine and parameters in the local YAML. To configure manually, merge this entry under `models` using a free loopback port.

```yaml
models:
  fast:
    engine: basalt-abliter8
    upstream_model: fast
    endpoint: http://127.0.0.1:18100/v1
    startup_timeout: 360
    idle_timeout_seconds: 600
    defaults: {temperature: 1.0, top_p: 1.0, min_p: 0.005}
    basalt:
      executable: /opt/basalt-abliter8/bin/basalt
      model_path: /models/downloads/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt/main/nemochonk-nano-gsq-rco-exl3-3.16bpw.basalt
      gpu: 0
      kv: fp8
      max_context: 8192
      model_options: {spec: 6, fit-max-tokens: true}
```

Use this ID in routes or directly in `POST /v1/chat/completions`. For native Anthropic Messages use `POST /v1/messages` with an explicit Basalt ID, `max_tokens`, `messages` and the gateway bearer key or `x-api-key`. Native streaming uses Anthropic events. Auto routing remains on the OpenAI endpoint.

```bash
curl -fsS http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $AI_GATEWAY_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"fast","messages":[{"role":"user","content":"Answer 2+2 with a digit."}],"max_tokens":64}'
```

- Original v0.8.0 lacks the Mistral 5 dialect. Use the fork for Mistral 5 EXL3 v8 and supported FITQ 2.0 packs. MXFP4, NVFP4, STQ and GGUF-backed packs depend on each engine's architecture support. Standalone `.gguf` files still use llama.cpp. Basalt validates the actual tensors. Never edit pack metadata.
- Mistral 5 supports FP8 or INT8 KV. Automatic placement uses GPU, RAM and disk. A large file can run with less VRAM than its size. On a 16 GiB RTX 5060 Ti with 30 GiB system RAM, short chat requests passed at 8192, 32768, 65536 and 131072 configured context with this 3.16 bpw pack. Full-length prompts need separate testing. Expect disk traffic and slower cold starts.
- Check **Gateway activity** for available memory and per-request readings. Keep expert counts automatic initially. If memory is tight, reduce context, turn off vision or drafting, increase RAM or VRAM reserves and inspect the engine log in Docker output. A forced termination can indicate host memory pressure. Explicit expert counts must fit. RAM residency budgets and prompt checkpoint counts are architecture-dependent. See the [fork flag reference](https://github.com/abliter8-ai/basalt/blob/v0.10.0-abliter8.3/docs/configuration/index.md).
- For optional Mistral 5 runtime ablation, place a trusted compatible `.safetensors` sidecar beside the pack and enter its filename on a separate fork ID. This applies the edit to every request on that ID. Leave blank for stock behavior. No second copy of the weights is needed.

## Install Basalt and Qwen4

The optional Linux installation below uses **Basalt v0.8.0**. For native use, set the example’s executable to the absolute path of `$BASALT_ROOT/bin/basalt`, working directory to the absolute installation directory and model path to the absolute value of `$PACK`. YAML does not expand these environment variables.

Use Linux x86-64 with AVX2, Blackwell SM 12.0, R580 or newer and CUDA 13 with cuBLAS. Ubuntu 24.04 meets the archive's glibc 2.38 and GCC 13 runtime minimums. Ubuntu 22.04 needs a container or source build. Leave system RAM for offloaded experts and GPU headroom for KV, context and other workloads. Use an SSD for Qwen4's n-gram table. Check [platforms](https://github.com/jesdga95/basalt/blob/v0.8.0/docs/platforms.md) for other architectures.

**Context and output limits** share one token budget. Dashboard-managed Basalt profiles enable `fit-max-tokens` so Basalt can reduce the output cap to the remaining space. For YAML-managed models, add `fit-max-tokens: true` under `basalt.model_options` alongside any vision settings. With a 262144 context, an Unsloth output limit of 258944 leaves only 3200 tokens for input and overhead before fitting. For everyday chat, try 8192 output tokens. If the input itself is too long, shorten the history or reduce attachments.

**Video input** uses FFmpeg shared libraries in the same environment as Basalt. The Basalt Docker target includes them. Rebuild and recreate older containers with the same Compose overlays. For native Ubuntu 24.04, run `sudo apt install libavformat60 libavcodec60 libavutil58 libswscale7` and restart Basalt. A `video off` warning about missing libraries affects video only. No extra model is needed.

For Qwen4, enable `model_options: {vision: dynamic}` and send a user message containing text and a part like `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,..."}, "max_frames":8}` to `/v1/chat/completions`. Replace the dots with the encoded clip. Check the log for `video on` at startup and `videos=1` after the request. Basalt samples frames and ignores audio.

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

From the repository root, use the following commands to download the pack only if absent and verify every section. An empty list of failed sections indicates success.

```bash
export PACK="$PWD/models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
test -s "$PACK" || uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir "$(dirname "$PACK")"
test -r "$PACK" && ls -lh "$PACK"
(cd "$BASALT_ROOT" && .venv/bin/python -c 'from tools.model_file import verify_all; import sys; bad=verify_all(sys.argv[1]); print("Failed sections", bad); sys.exit(bool(bad))' "$PACK")
```

### Basalt options

- Explicit request fields override `defaults`. Omitted sampling fields use the engine defaults. Qwen4 accepts `none`, `low`, `medium`, `high` and `max` (medium maps to high, max to xhigh). Use `none` for short checks. Reasoning consumes the output budget. Tools, schemas, thinking and image parts pass through. Set `model_options: {vision: dynamic}` for image input on a compatible pack. Basalt validates native features. Use one choice per request.
- Use native hyphenated keys in [advanced settings](https://github.com/jesdga95/basalt/blob/v0.8.0/docs/configuration/index.md). Use strings for environment values and individual argument tokens. Avoid duplicate settings. Orchestra owns idle shutdown. The optional model credential is read from the environment and passed via a private key file. Bind managed servers to loopback.
- For an existing single-model v2 file use `basalt.config_file` instead of generated model/server fields. Match the alias and binding. A trusted top-level `start_command` overrides generation entirely and must handle its own configuration and authentication. Prefer an argv list. Legacy strings run in a shell.
- For external Basalt keep `engine: basalt`, endpoint, alias and optional key, omitting both the nested block and command. It must already be loaded. Use `engine: remote` for generic OpenAI endpoints.

## Use the API

Use the mixed-engine example and export the same gateway key in the client shell. The last example runs the OpenAI Python SDK through uv.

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

| Endpoint | Behavior |
| --- | --- |
| `GET /v1/models` | Lists registered IDs, plus `auto` and named profiles. Route aliases are not added separately. |
| `POST /v1/chat/completions` | Chat, Auto Compact Mode, client tools and optional SSE streaming. Support for tools, schemas and multimodal input depends on the selected engine and model. |
| `POST /v1/completions` | Legacy text completion with a string prompt, explicit registry ID and optional streaming or `suffix`. |
| `GET /health` | Gateway status, model state, managed processes and request activity. |
| `GET /health/metrics` | Request count and uptime in JSON. |
| `GET /health/readiness` | Reports gateway readiness without loading models. |

The chat endpoint accepts up to 64 MiB per request by default. Change `gateway.max_chat_body_mib` to a positive integer in `config.yaml` and restart the gateway to adjust it. This counts the entire JSON body, including history and base64 images, before Auto Compact. Other endpoints retain a 10 MiB limit. If a long chat hits HTTP 413, reduce repeated attachments or raise the limit with available memory and upstream limits in mind. Model context and output token limits are separate.

Send a stable, unique `X-Session-ID` header on chat requests to reuse conversation context. Use a different ID per conversation. The gateway stores sessions under `gateway.session_directory` (default `ai-gateway/sessions`) and keeps `gateway.max_recent_messages` recent messages (default 20). Protect these files like chat history.

### Experimental local tools

`tools.enabled` defaults to false. The authenticated endpoints `POST /tool/git` and `POST /tool/docker` accept a JSON command such as `{"command":"status"}` for Git. The corresponding `allowed_git_commands` and `allowed_docker_commands` lists control access. Commands run with the gateway account's permissions. Keep these endpoints disabled for untrusted clients. Model-generated tool calls are separate from this API.

## Optional GPU leases

If another application shares your NVIDIA GPU, enable the [lease overlay](compose.gpu-lease.yaml) to reserve it between inference turns. Coordination is disabled by default. The gateway can unload an idle, gateway-managed Basalt model and reload it on demand once enough VRAM is free. An active stream keeps its slot until completion or disconnect.

Follow the [setup and migration guide](GPU.md) to create a dedicated secret, choose a private bind address and enable the overlay. The management API runs on port 8091, separate from the public inference API on port 8000.

**Client handoff.** On provisioned hosts, look for `.gpu-private/mcp.env` in the repository root. The leading dot hides the directory in most file managers. The file contains `GPU_COORDINATOR_URL` and `GPU_COORDINATOR_TOKEN`. Keep it owner-readable only. Fresh clones do not contain credentials. Use the private host URL without a path suffix and the same secret as `.gpu-private/token`.

If a tool returns a queued result during a lease, GPU inference responds with HTTP 503 and `Retry-After: 5`. Retry the same turn without dispatching the external job again. Clients that cannot retry should wait until the job releases the lease.

**Upgrading from built-in image generation.** The Images API, signed media links and dashboard generation settings have been removed. Preserve the old media volume and follow the [migration steps](GPU.md#upgrade-and-data-preservation). Vision, image attachments and client-supplied tools remain available.

## Docker

Run Compose from the repository root. Prepare `ai-gateway/config.yaml` and set `AI_GATEWAY_API_KEY` in the shell or a private root `.env` file. The supplied Compose files forward the gateway key. Add any upstream environment variables to the service explicitly. Choose **one** deployment.

| Build | Compose arguments | Included runtimes |
| --- | --- | --- |
| CPU | `-f docker-compose.yml.cpuonly` | CPU llama.cpp |
| NVIDIA | `-f docker-compose.yml.gpu` | CUDA llama.cpp |
| NVIDIA with Basalt | `-f docker-compose.yml.gpu -f compose.basalt.yaml` | GPU build plus Basalt v0.8.0 and its locked Python environment |

Place weights under the ignored [models directory](models/) and use **container paths** in YAML. The read-only mount maps `./models` to `/models`. Use `/opt/llama.cpp/build/bin/llama-server` and the Basalt paths from the mixed example. Logs under `/app/logs` persist in `./logs`. Add writable mounts for `/app/sessions` if those files must survive container replacement. Inside Docker, loopback refers to the container.

For GPU deployments, install the host driver and follow [NVIDIA's Container Toolkit instructions](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for your distribution and Docker runtime. Verify GPU access before building.

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.1.1-runtime-ubuntu24.04 nvidia-smi
```

The following Bash example selects Basalt with BuildKit. For another build, replace the array contents with the appropriate Compose arguments and skip unavailable runtime checks. Builds do not download model weights.

```bash
files=(-f docker-compose.yml.gpu -f compose.basalt.yaml)
docker compose "${files[@]}" config -q
docker compose "${files[@]}" build
docker compose "${files[@]}" run --rm ai-gateway llama-server --version
docker compose "${files[@]}" run --rm ai-gateway /opt/basalt/bin/basalt doctor
docker compose "${files[@]}" up -d
docker compose "${files[@]}" ps
docker compose "${files[@]}" logs -f ai-gateway
```

Stop the deployment with `docker compose "${files[@]}" down` in the same shell. The GPU overlay enables an init process and a two-minute shutdown grace period.

## Persistent services

Choose one startup method. The supplied services and Compose publish port 8000 on all interfaces. Restrict access with a firewall and use TLS for remote clients. Keep upstream servers on loopback where possible. Protect health and documentation routes at the proxy because those routes do not require the gateway bearer key.

Native scripts expect `ai-gateway/.venv` and a trusted `~/.config/local-ai/gateway.env` file with one `KEY=value` per line. Save the generated key once, then add any upstream credentials privately. The following preserves an existing file. If one already exists, use its key for clients.

```bash
mkdir -p "$HOME/.config/local-ai"
env_file="$HOME/.config/local-ai/gateway.env"
test -e "$env_file" || (umask 077 && printf 'AI_GATEWAY_API_KEY=%s\n' "${AI_GATEWAY_API_KEY:?Set the gateway key first}" > "$env_file")
chmod 600 "$env_file"
```

| Startup method | Install or start from the repository root | Inspect |
| --- | --- | --- |
| Linux systemd user service | `bash ai-gateway/scripts/install-systemd-user-service.sh` | `systemctl --user status ai-gateway` and `journalctl --user -u ai-gateway -f` |
| Interactive Bash with tmux | `bash ai-gateway/scripts/ensure-local-ai.sh` | `tmux attach -t local-ai` and `tail -f ai-gateway/logs/gateway.log` |
| macOS desktop login | `bash ai-gateway/scripts/install-launchd-user-service.sh` from the desktop session | `launchctl print "gui/$(id -u)/local.ai-gateway"` |
| Headless macOS | `sudo bash ai-gateway/scripts/install-launchd-headless-service.sh` from the target user's session | `launchctl print system/local.ai-gateway` |

On Linux, `loginctl enable-linger "$USER"` optionally keeps the user service running after logout. For tmux on interactive login, add `bash "$HOME/openai-orchestra/ai-gateway/scripts/ensure-local-ai.sh"` to `~/.bashrc` with the correct checkout path. On macOS use llama.cpp or a remote engine and check `ai-gateway/logs/` for launchd output.

## Testing and upgrades

Run regression tests with the example registry, independently of your production configuration. The optional hardware test uses a temporary configuration and loopback port. It needs the GPU free and the `BASALT_ROOT` and `PACK` variables from installation.

```bash
(cd ai-gateway && ORCHESTRA_CONFIG=config_example.yaml .venv/bin/python -m unittest discover -s tests)
(cd ai-gateway && .venv/bin/python -m tests.hardware_smoke "$BASALT_ROOT" "$PACK")
```

Append the absolute llama-server and GGUF paths as two more arguments to the hardware test to verify switching in both directions. The test checks model discovery, cold inference, warm streaming, process reuse and idle release.

Before upgrading, record `git rev-parse HEAD` and back up the private YAML outside the checkout. Run `git pull --ff-only origin main`, update the gateway dependencies using the quick-start command and run the tests. Validate edited paths before restarting your chosen service. For systemd use `systemctl --user restart ai-gateway`. To roll back, restore the saved YAML and restart. For a code rollback deploy the recorded revision in a separate checkout.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| 401 or upstream authentication failure | Compare the client's bearer key with the gateway key. Check the model's separate `api_key_env` in the running service. |
| 400 for an unknown model | Check `GET /v1/models`. Use the public registry ID for legacy completions. |
| 413 as a chat grows | Remove repeated attachments or increase `gateway.max_chat_body_mib` and restart the gateway. Check your reverse proxy's request limit too. Auto Compact runs after the size check. |
| Chat stops midway through a tool call | Look for `finish=length` and `Tool turn retry` in **Logs**. If the retry also runs out of tokens, ask for smaller edits or increase the client's output limit. |
| 503 or slow cold starts | Check `GET /health`, startup timeout, executable permissions and server logs. Check both Auto Compact model IDs. |
| Basalt responds but stays unavailable | Compare the configured alias with the loaded model and check the loading and sleep states. Verify the pack and run `basalt doctor`. |
| Memory remains allocated | Check managed PIDs, persistent models, active streams and separately started servers. Stop external servers through their own service manager. |
| No GPU in Docker | Confirm host GPU access, toolkit configuration and selection of the GPU Compose file. |

Health reports last observed state, ownership, progress, PID, idle and startup seconds and last failure. Inspect service stderr and Basalt's reported engine log on startup errors. Check `ss -ltnp`, `nvidia-smi`, `free -h`, `ldconfig -p | grep cublas` and `"$BASALT_ROOT/bin/basalt" doctor`. Check the alias in `curl -sS http://127.0.0.1:8010/v1/status` with upstream authorization if configured. Reduce context or free memory on allocation failures.

For comparisons, use equivalent packs and report quantization differences. Fix context, prompt, token budget, temperature, top-p and thinking. Run one cold request then several warm streams per backend. Measure elapsed time to first nonempty content delta and to completion using a monotonic clock. Record server prompt and generation rates from timing fields or engine logs. Sample GPU memory with `nvidia-smi --query-gpu=memory.used --format=csv -lms 200` and available RAM with `vmstat 1`. Compare peak changes against idle baselines. Time unload from the stop log to port closure and memory recovery.
