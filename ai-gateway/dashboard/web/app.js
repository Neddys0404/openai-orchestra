"use strict";
const $ = (id) => document.getElementById(id),
  all = (q) => document.querySelectorAll(q);
const paths = {
  image: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 17l5-5 4 4 5-6 4 5M9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  key: "M14 13a6 6 0 1 0-3-3L3 18v3h4v-3h3v-2zM17 7h.01",
  tune: "M3 7h4m4 0h10M3 17h10m4 0h4M7 4h4v6H7zM13 14h4v6h-4z",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  terminal: "M4 6l6 6-6 6m9 0h7",
  exit: "M10 4H4v16h6m-1-8h12m-5-5 5 5-5 5",
  refresh: "M20 10a8 8 0 1 0-1 7M20 4v6h-6",
  plus: "M12 4v16M4 12h16",
  box: "M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  bars: "M4 20v-8m5 8V4m6 16V9m5 11V6",
  disk: "M3 14l3-10h12l3 10v6H3zM3 14h18m-14 3h.1m4 0h.1",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  brain: "M9 3a3 3 0 0 0-3 3v1a3 3 0 0 0-2 5 3 3 0 0 0 1 5 3 3 0 0 0 4 3V3Zm6 0a3 3 0 0 1 3 3v1a3 3 0 0 1 2 5 3 3 0 0 1-1 5 3 3 0 0 1-4 3V3Z",
  stop: "M6 6h12v12H6z",
  play: "M6 4v16l14-8z",
  arrow: "M3 12h18m-6-6 6 6-6 6",
  check: "M4 12l5 5L20 6",
};
function icon(name) {
  const i = document.createElement("i");
  i.innerHTML =
    '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>';
  return i;
}
all("[data-icon]").forEach((i) => i.replaceWith(icon(i.dataset.icon)));
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
const size = (b) =>
  b >= 1073741824 ? (b / 1073741824).toFixed(1) + " GiB" : (b / 1048576).toFixed(1) + " MiB";
const filename = (s) => s.split("/").pop();
let key = "",
  data,
  tab = "overview",
  filter = "",
  selected = "",
  profile = "auto",
  paused = false,
  busy = false,
  refreshing = false,
  timer,
  lastCount,
  historySamples = [],
  lastFiles;
function toast(text) {
  clearTimeout(timer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timer = setTimeout(() => ($("toast").hidden = true), 6000);
}
async function api(path, method = "GET", body) {
  const res = await fetch("/api/" + path, {
    method,
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": path === "client-key" ? "text/plain" : "application/json",
    },
    body: path === "client-key" ? body : JSON.stringify(body),
  });
  if (res.status === 401) {
    $("login").hidden = false;
    $("workspace").hidden = true;
    key = "";
    throw Error("Incorrect dashboard key.");
  }
  const value = await res.json();
  if (!res.ok)
    throw Error(
      Array.isArray(value.detail)
        ? value.detail.map((x) => x.loc.at(-1) + ": " + x.msg).join("; ")
        : value.detail || "Request failed",
    );
  return value;
}
function show(view) {
  if (view !== "preferences") clearKey();
  tab = view;
  $("preferences").hidden = view !== "preferences";
  $("reasoning").hidden = view !== "reasoning";
  $("add").hidden = view === "preferences" || view === "reasoning";
  if (view === "preferences") fillSettings();
  if (view === "reasoning") fillReasoning();
  all("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === view));
  $("title").textContent = {
    overview: "Model dashboard",
    downloads: "Downloads",
    logs: "Gateway activity",
    reasoning: "Reasoning profiles",
    preferences: "Settings",
  }[view];
  $("overview").hidden = view !== "overview";
  $("downloads").hidden = view !== "downloads";
  $("logs").hidden = view === "downloads" || view === "preferences" || view === "reasoning";
  $("logs").style.marginTop = view === "logs" ? "0" : "22px";
  $("logTools").hidden = view !== "logs";
  $("expand").hidden = view === "logs";
  renderLog();
  window.scrollTo(0, 0);
}
function renderLog() {
  if (!data || paused) return;
  const query = tab === "logs" ? $("find").value.toLowerCase() : "";
  const rows = data.events
    .filter((e) => e.message.toLowerCase().includes(query))
    .slice(tab === "logs" ? -300 : -4)
    .reverse();
  $("events").replaceChildren(
    ...rows.map((e) => {
      const row = el("div", null, "event");
      row.append(
        el("time", new Date(e.time * 1000).toLocaleTimeString([], { hour12: false })),
        el("span", e.message),
      );
      return row;
    }),
  );
  if (!rows.length) $("events").append(el("p", "No matching events.", "empty"));
}
function renderJobs() {
  const n = data.jobs.filter((j) => ["Downloading", "Queued"].includes(j.status)).length;
  $("pending").hidden = !n;
  $("pending").textContent = n;
  if (tab !== "downloads") return;
  $("jobs").replaceChildren(
    ...data.jobs.map((j) => {
      const line = el("div", null, "job"),
        top = el("div", null, "flex");
      top.append(el("b", j.name));
      line.append(
        top,
        el(
          "p",
          j.status +
            " · " +
            size(j.received) +
            (j.total ? " / " + size(j.total) + " · " + Math.floor((100 * j.received) / j.total) + "%" : "") +
            (j.error ? " · " + j.error : ""),
        ),
      );
      if (["Queued", "Downloading"].includes(j.status)) {
        const cancel = el("button", "Cancel", "text");
        cancel.onclick = async () => {
          try {
            await api("cancel", "POST", { url: j.name });
            await refresh();
          } catch (e) {
            toast(e.message);
          }
        };
        top.append(cancel);
        const progress = el("progress");
        if (j.total) {
          progress.max = j.total;
          progress.value = j.received;
        }
        line.append(progress);
      }
      return line;
    }),
  );
  if (!data.jobs.length)
    $("jobs").append(el("p", "No downloads yet. Use Download model to add a file.", "empty"));
}
function renderLibrary(force = false) {
  const term = $("query").value.toLowerCase();
  const signature = JSON.stringify([data.files, data.slots, filter, selected, term]);
  if (!force && signature === lastFiles) return;
  lastFiles = signature;
  const rows = data.files.filter(
    (f) => (!filter || f.engine === filter) && f.path.toLowerCase().includes(term),
  );
  $("files").replaceChildren(
    ...rows.map((f) => {
      const b = el("button", null, "file" + (f.path === selected ? " selected" : ""));
      b.title = f.path;
      b.setAttribute("aria-pressed", f.path === selected);
      const info = el("div");
      const slots = Object.keys(data.slots).filter((n) => data.slots[n].profile?.path === f.path);
      info.append(
        el("b", filename(f.path)),
        el(
          "p",
          [
            f.engine,
            ...slots,
            f.parts > 1 ? f.parts + " parts" : "",
            f.path.split("/").slice(0, -1).join("/"),
          ]
            .filter(Boolean)
            .join(" · "),
        ),
      );
      const tick = el("span", null, "tick");
      if (f.path === selected) tick.append(icon("check"));
      b.append(icon(f.engine === "basalt" ? "layers" : "box"), info, el("span", size(f.size)), tick);
      b.disabled = busy;
      b.onclick = () => choose(f.path);
      return b;
    }),
  );
  if (!rows.length)
    $("files").append(
      el(
        "p",
        data.files.length
          ? "No matches. Try a different filter."
          : "No complete models found. Download a GGUF or Basalt file to get started.",
        "empty",
      ),
    );
}
function choose(path) {
  const current = data.slots[$("slot").value]?.profile;
  selected = path || current?.path || data.files[0]?.path || "";
  const file = data.files.find((f) => f.path === selected);
  const baseline = {
    persistent: data.slots[$("slot").value]?.persistent,
    context: 8192,
    layers: 99,
    gpu: 0,
    kv: "int8",
    idle: 600,
  };
  const source = current?.path === selected ? current : baseline;
  for (const field of $("settings").elements) {
    if (!field.name) continue;
    if (field.type === "checkbox") field.checked = !!source[field.name];
    else field.value = source[field.name] ?? "";
  }
  $("chosen").textContent = filename(selected) || "Select a model";
  $("chosen").title = selected;
  $("engine").textContent = file ? file.engine + " · " + size(file.size) : "File unavailable";
  all(".basalt").forEach((x) => (x.hidden = file?.engine !== "basalt"));
  all(".gguf").forEach((x) => (x.hidden = file?.engine === "basalt"));
  renderLibrary(true);
  controls();
}
function controls() {
  const name = $("slot").value,
    slot = data.slots[name],
    state = data.health.models[name];
  $("settings").hidden = !slot;
  $("renameModel").disabled = $("slot").disabled = busy || !slot;
  $("newModel").disabled = busy || !data.files.some((f) => f.path === selected);
  $("reset").hidden = !slot?.custom || slot.created;
  $("deleteModel").disabled = busy || !slot;
  const pinned = $("settings").elements.persistent.checked;
  $("pinNote").hidden = !pinned;
  $("settings").elements.idle.readOnly = pinned;
  $("noSlot").hidden = !!slot;
  $("reset").disabled = busy || !slot?.custom;
  for (const field of $("settings").elements) field.disabled = busy;
  $("stop").disabled = busy || !state?.managed;
  all(".actions button[value]").forEach(
    (b) => (b.disabled = busy || !data.files.some((f) => f.path === selected)),
  );
  $("notice").textContent = busy
    ? "Waiting for the gateway… " + (state?.percent != null ? state.percent + "%" : "")
    : (slot?.custom ? "Dashboard profile" : "YAML profile") +
      " · " +
      (state?.state === "unknown" ? "not checked" : state?.state) +
      ". Saving applies this profile and stops the current server.";
}
function renderStats() {
  const h = data.health,
    gb = data.disk,
    gguf = data.files.filter((f) => f.engine === "llama.cpp").length;
  $("count").textContent = data.files.length;
  $("formats").textContent = gguf + " GGUF · " + (data.files.length - gguf) + " Basalt";
  $("running").textContent = h.managed_models.length;
  $("servers").textContent = h.managed_models.join(", ") || "No active processes";
  $("requests").textContent = h.requests.toLocaleString();
  $("uptime").textContent =
    "Up " + Math.floor(h.uptime_seconds / 3600) + "h " + Math.floor((h.uptime_seconds / 60) % 60) + "m";
  if (lastCount != null) historySamples.push(Math.max(0, h.requests - lastCount));
  historySamples = historySamples.slice(-12);
  lastCount = h.requests;
  const samples = [...Array(12 - historySamples.length).fill(0), ...historySamples];
  $("bars").replaceChildren(
    ...samples.map((v) => {
      const bar = el("span"),
        fill = el("em");
      fill.style.height = (v / Math.max(...samples, 1)) * 100 + "%";
      bar.append(fill);
      return bar;
    }),
  );
  const used = Math.round(100 * (1 - gb.free / gb.total));
  $("used").textContent = used + "%";
  $("ring").setAttribute("stroke-dasharray", used + " 100");
  $("space").textContent = size(gb.free);
  $("capacity").textContent = "Free of " + size(gb.total);
}
async function refresh(wait = false) {
  if (!key) return;
  if (wait) while (refreshing) await new Promise((resolve) => setTimeout(resolve, 50));
  if (refreshing) return;
  refreshing = true;
  try {
    const first = !data;
    data = await api("state");
    $("login").hidden = true;
    $("workspace").hidden = false;
    $("connected").classList.add("online");
    $("connected").textContent = "Online";
    const names = Object.keys(data.slots);
    const prior = $("slot").value;
    if (first || JSON.stringify(names) !== JSON.stringify(Array.from($("slot").options, (o) => o.value))) {
      $("slot").replaceChildren(...names.map((n) => new Option(n, n)));
      if (names.includes(prior)) $("slot").value = prior;
      else choose();
    }
    if (first) {
      show("overview");
    }
    renderStats();
    renderLibrary();
    renderLog();
    renderJobs();
    controls();
  } catch (e) {
    $("connected").textContent = "Offline";
    $("connected").classList.remove("online");
    if (!$("login").hidden) $("loginError").textContent = e.message;
  } finally {
    refreshing = false;
  }
}
$("signin").onsubmit = async (e) => {
  e.preventDefault();
  key = $("key").value.trim();
  $("key").value = "";
  $("loginError").textContent = "";
  await refresh();
};
$("logout").onclick = () => location.reload();
$("refresh").onclick = async () => {
  await refresh();
  toast($("connected").textContent === "Online" ? "Library refreshed" : "Connection lost");
};
all("[data-tab]").forEach(
  (b) =>
    (b.onclick = () => {
      show(b.dataset.tab);
      renderJobs();
    }),
);
all("[data-filter]").forEach(
  (b) =>
    (b.onclick = () => {
      filter = b.dataset.filter;
      all("[data-filter]").forEach((x) => x.classList.toggle("active", x === b));
      renderLibrary();
    }),
);
$("query").oninput = () => renderLibrary();
$("slot").onchange = () => choose();
$("expand").onclick = () => show("logs");
$("find").oninput = renderLog;
$("pause").onclick = () => {
  paused = !paused;
  $("pause").textContent = paused ? "Resume" : "Pause";
  renderLog();
};
$("add").onclick = () => {
  $("downloadError").textContent = "";
  $("modal").showModal();
  $("url").focus();
};
$("close").onclick = () => $("modal").close();
$("download").onsubmit = async (e) => {
  e.preventDefault();
  const button = e.submitter;
  button.disabled = true;
  try {
    await api("downloads", "POST", { url: $("url").value });
    $("url").value = "";
    $("modal").close();
    show("downloads");
    await refresh();
  } catch (err) {
    $("downloadError").textContent = err.message;
  } finally {
    button.disabled = false;
  }
};
async function change(action) {
  if (busy) return;
  const name = $("slot").value;
  if (action === "delete" && !confirm(
    "Delete model ID “" + name + "” from the gateway and config.yaml? This unloads the model and removes its saved settings and any route with the same name pointing to this model. Model files stay on disk."
  )) return;
  if (action === "reset" && !confirm("Unload " + name + " and restore its original YAML settings?")) return;
  const profile = currentProfile();
  busy = true;
  controls();
  renderLibrary(true);
  try {
    const path = "models/" + encodeURIComponent(name);
    if (action === "delete") await api(path + "/id", "DELETE");
    else if (action === "reset") await api(path, "DELETE");
    else if (action === "stop") await api(path + "/stop", "POST");
    else await api(path, "PUT", { profile, load: action === "load" });
    await refresh(true);
    if (action === "reset" || action === "delete") choose();
    toast(
      name +
        " · " +
        {
          delete: "ID deleted",
          reset: "Original restored",
          save: "Settings saved",
          load: "Model ready",
          stop: "Server unloaded",
        }[action],
    );
  } catch (e) {
    toast(e.message);
  } finally {
    busy = false;
    controls();
    renderLibrary(true);
  }
}
$("settings").onsubmit = (e) => {
  e.preventDefault();
  change(e.submitter.value);
};
$("deleteModel").onclick = () => change("delete");
$("reset").onclick = () => change("reset");
$("stop").onclick = () => change("stop");
setInterval(refresh, 2000);

function currentProfile() {
  const profile = { path: selected };
  for (const f of $("settings").elements)
    if (f.name)
      profile[f.name] =
        f.type === "checkbox"
          ? f.checked
          : f.name === "kv"
            ? f.value
            : f.value === ""
              ? null
              : Number(f.value);
  return profile;
}
$("settings").elements.persistent.onchange = controls;
let renameFrom = "";
$("renameModel").onclick = () => openIdDialog($("slot").value);
$("newModel").onclick = () => openIdDialog("");
function openIdDialog(prior) {
  if (!prior && !$("settings").reportValidity()) return;
  renameFrom = prior;
  $("idTitle").textContent = prior ? "Rename model ID" : "Add model ID";
  $("idSubmit").textContent = prior ? "Rename ID" : "Create ID";
  $("idHint").hidden = !!prior;
  $("createFile").textContent = prior ? "Unload " + prior + " and update its configuration references. Clients using the old ID may need updating." : selected;
  $("newName").value = prior;
  $("createError").textContent = "";
  $("createDialog").showModal();
};
$("dismiss").onclick = () => $("createDialog").close();
$("createForm").onsubmit = async (e) => {
  e.preventDefault();
  const name = $("newName").value;
  e.submitter.disabled = true;
  try {
    if (renameFrom) await api("models/" + encodeURIComponent(renameFrom) + "/rename", "POST", {name});
    else await api("models/" + encodeURIComponent(name), "POST", currentProfile());
    $("createDialog").close();
    await refresh(true);
    $("slot").value = name;
    choose();
    toast(renameFrom ? "Renamed " + renameFrom + " to " + name : "Added " + name + " to /v1/models");
  } catch (error) {
    $("createError").textContent = error.message;
  } finally {
    e.submitter.disabled = false;
  }
};
function settingStatus(id, enabled) {
  $(id).textContent = enabled ? "Enabled" : "Disabled";
  $(id).classList.toggle("enabled", !!enabled);
}
function compactSummary() {
  const info = (data.profiles || {})[profile];
  const on = info ? info.enabled !== false : data.auto_compact.enabled;
  const layers = info ? info.layers : data.auto_compact.layers.length;
  settingStatus("compactStatus", on || layers);
  if (!on && layers) $("compactStatus").textContent = "Layers only";
  $("compactRoute").textContent = info
    ? info.display_name + (info.execution_model_id ? " → " + info.execution_model_id : "")
    : "";
}
function syncLayers() {
  const fields = $("compact").elements;
  const ids = new Set([fields.compaction_model_id.value, fields.execution_model_id.value]);
  const count = Number($("layerCount").value);
  all("#reasoningLayers fieldset").forEach((row, i) => {
    const details = row.querySelector("details");
    if (row.hidden && i < count) details.open = i === count - 1;
    row.hidden = row.disabled = i >= count;
    if (row.hidden) return;
    const model = row.elements.model_id.value;
    ids.add(model);
    row.querySelector("strong").textContent = (i + 1) + " · " + row.elements.namedItem("name").value;
    row.querySelector(".settingTitle span").textContent = model;
  });
  $("layerWarning").hidden = !count || ids.size < 2;
}
$("compact").addEventListener("input", syncLayers);
function fillLayers(options, config) {
  // The editor must show the selected profile's own layers, not the default
  // profile's; config is the fetched profile settings (or the flat defaults).
  const layers = (config || data.auto_compact).layers || [];
  const limit = data.max_reasoning_layers;
  $("layerCount").replaceChildren(...Array.from({length: limit + 1}, (_, i) => new Option(i, i)));
  $("layerCount").value = layers.length;
  $("reasoningLayers").replaceChildren();
  for (let i = 0; i < limit; i++) {
    const row = $("layerTemplate").content.firstElementChild.cloneNode(true);
    row.elements.model_id.replaceChildren(...options());
    const values = layers[i] || {name: "Layer " + (i + 1), model_id: config.execution_model_id};
    for (const [key, value] of Object.entries(values)) row.elements.namedItem(key).value = value ?? "";
    $("reasoningLayers").append(row);
  }
  syncLayers();
}
function modeBadge(info) {
  const b = el("span", null, "pill" + (info.enabled ? " enabled" : ""));
  b.textContent = info.built_in ? "built-in" : "custom";
  return b;
}
// Singular model IDs (Overview → Add ID) answer directly and never have an
// auto-mode profile. Image-generation routes (image_gen and its aliases) only
// serve image generation, so they never belong in the pipeline list either.
// A card would appear only for a profile the engine already shadowed over
// such an ID, which is invalid and confusing, so never show it.
function autoModeNames() {
  const modes = data.profiles || {};
  const singular = new Set([...(data.text_models || []), ...(data.image_models || [])]);
  return Object.keys(modes).filter(
    (name) => !singular.has(name) && !(modes[name] || {}).error,
  );
}
function renderModes() {
  const modes = data.profiles || {};
  const names = autoModeNames();
  if (!names.includes(profile)) profile = names[0] || "auto";
  $("modeCount").textContent = names.length + (names.length === 1 ? " mode" : " modes");
  $("modeList").replaceChildren(
    ...names.map((name) => {
      const info = modes[name];
      const card = el("div", null, "modecard" + (name === profile ? " selected" : ""));
      card.setAttribute("role", "option");
      card.setAttribute("aria-selected", name === profile);
      card.tabIndex = 0;
      const head = el("div", null, "flex");
      head.append(el("b", info.display_name), modeBadge(info));
      const meta = el("p");
      meta.textContent = [
        info.execution_model_id ? "executes: " + info.execution_model_id : "",
        info.enabled === false ? "compaction off" : "compaction on",
        info.layers + (info.layers === 1 ? " layer" : " layers"),
      ]
        .filter(Boolean)
        .join(" · ");
      const id = el("code", null, "modeid");
      id.textContent = name;
      card.append(head, meta, id);
      card.onclick = () => selectMode(name);
      card.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectMode(name);
        }
      };
      return card;
    }),
  );
  if (!names.length)
    $("modeList").append(
      el(
        "p",
        'No auto modes yet. Create one with "+ New auto mode" — the built-in "auto" appears here as soon as it has settings to edit.',
        "empty",
      ),
    );
}
function pipelineStages(info) {
  const stages = [];
  if (info.enabled !== false)
    stages.push({ name: "Compaction", model: info.compaction_model_id, kind: "compact" });
  for (const layer of info.layers_detail || [])
    stages.push({ name: layer.name, model: layer.model_id, kind: "layer" });
  stages.push({ name: "Execution", model: info.execution_model_id, kind: "exec" });
  return stages;
}
function renderPipeline() {
  const info = (data.profiles || {})[profile];
  $("pipelineTitle").textContent = info ? "Pipeline · " + info.display_name : "Pipeline";
  $("pipelineBadge").textContent = info ? info.display_name : "";
  const stages = info ? pipelineStages(info) : [];
  $("pipeline").replaceChildren(
    ...stages.flatMap((stage, i) => {
      const node = el("div", null, "stage " + stage.kind);
      node.append(el("b", stage.name), el("span", stage.model || "—"));
      const parts = [node];
      if (i < stages.length - 1) {
        const arrow = el("span", null, "stagearrow");
        arrow.append(icon("arrow"));
        parts.push(arrow);
      }
      return parts;
    }),
  );
  if (!stages.length) $("pipeline").append(el("p", "Select an auto mode.", "empty"));
  $("modeHint").textContent = info
    ? 'Clients select this mode with "model": "' +
      profile +
      '". Singular model IDs (Overview → Add ID) bypass this pipeline entirely.'
    : "";
}
async function selectMode(name) {
  profile = name;
  renderModes();
  renderPipeline();
  await fillModeEditor();
}
async function fillReasoning() {
  renderModes();
  renderPipeline();
  if (profile === "auto" && !autoModeNames().includes("auto")) {
    // The built-in profile is only editable once it carries settings.
    $("profileCard").hidden = true;
    return;
  }
  $("profileCard").hidden = false;
  await fillModeEditor();
}
async function fillModeEditor() {
  const info = (data.profiles || {})[profile];
  $("renameProfile").disabled = $("deleteProfile").disabled = busy || !info;
  $("deleteProfile").hidden = profile === "gateway";
  $("profileTitle").textContent = info ? "Edit · " + info.display_name : "Edit auto mode";
  let config = data.auto_compact;
  if (profile !== "auto") {
    try {
      config = await api("profiles/" + encodeURIComponent(profile));
    } catch (e) {
      toast(e.message);
      return;
    }
  }
  const fields = $("compact").elements;
  const options = () => data.text_models.map((name) => new Option(name, name));
  fields.modeid.value = profile;
  fields.display.value = (info || {}).display_name || "";
  for (const field of fields) {
    if (!field.name || field.name === "display" || field.name === "modeid") continue;
    if (field.name.endsWith("_model_id")) field.replaceChildren(...options());
    if (field.type === "checkbox") field.checked = config[field.name];
    else field.value = config[field.name];
  }
  fillLayers(options, config);
  compactSummary();
  fillImageSettings();
}
function fillSettings() {
  $("keySource").textContent = data.key_rotated ? "Rotated" : "Configured";
}
function syncImageControls() {
  const fields = $("images").elements;
  const off = !fields.universal.checked;
  fields.max_images.disabled = off;
  fields.invocation_mode.disabled = fields.system_prompt.disabled = off;
  // The direct Images API still uses the runtime and sampling settings.
}
$("images").addEventListener("change", syncImageControls);
function fillImageSettings() {
  const image = data.image;
  $("images").hidden = !image;
  settingStatus("imageStatus", image?.available && image.params.universal);
  $("imageName").textContent = image?.model || "No image runtime configured";
  $("imageInfo").textContent = image
    ? (image.available ? "Image backend configured and available." : "Backend unavailable. Check the executable and model files.")
    : "Enable image_generation in config.yaml to edit this runtime.";
  if (!image) return;
  $("imageModel").replaceChildren(...(image.models || [image.model]).map(name => new Option(name,name)));
  $("toolCompatibility").textContent = Object.entries(image.compatibility || {}).map(([name, mode]) => name + " · " + mode).join(" | ");
  $("resetImage").disabled = !image.custom;
  $("images").elements.sampling_method.replaceChildren(...image.samplers.map((v) => new Option(v, v)));
  for (const field of $("images").elements) {
    if (!field.name) continue;
    const value = image.params[field.name];
    if (field.type === "checkbox") field.checked = value;
    else field.value = Array.isArray(value) ? value.join(", ") : (value ?? "");
  }
  syncImageControls();
}
function formValues(form) {
  const values = {};
  for (const field of form.elements) {
    if (!field.name || (form === $("compact") && field.closest("fieldset"))) continue;
    values[field.name] =
      field.type === "checkbox"
        ? field.checked
        : field.name === "allowed_sizes"
          ? field.value.split(",").map((s) => s.trim().toLowerCase())
          : field.value === ""
            ? null
            : field.name === "auto_fit"
              ? field.value === "true"
              : field.type === "number"
                ? Number(field.value)
                : field.value;
  }
  return values;
}
let modeDialogFrom = "";
// Client-side check so conflicts surface immediately; the server re-validates
// every create/rename/display-name write with the same rules.
function modeNameConflict(name, prior) {
  if (!name || name === prior) return "";
  if (name in (data.profiles || {}))
    return 'An auto mode named "' + name + '" already exists.';
  if ((data.text_models || []).includes(name) || (data.image_models || []).includes(name))
    return (
      '"' +
      name +
      '" is already a singular model ID or image route. Mode names must differ from every model ID and route name.'
    );
  if (name === "auto" || name === "gateway")
    return "auto and gateway are reserved built-in names.";
  if (!/^[A-Za-z0-9][A-Za-z0-9_. -]{0,63}$/.test(name))
    return "Use 1-64 letters, digits, spaces, dots, underscores or hyphens.";
  if (name !== name.trim()) return "The mode name cannot start or end with a space.";
  return "";
}
function validateModeDialog() {
  const name = $("modeName").value.trim();
  const error = modeNameConflict(name, modeDialogFrom);
  $("modeDialogError").textContent = error;
  $("modeSubmit").disabled = !!error;
  return !error;
}
function openModeDialog(prior) {
  modeDialogFrom = prior;
  $("modeDialogTitle").textContent = prior ? "Rename auto mode" : "New auto mode";
  $("modeSubmit").textContent = prior ? "Rename mode" : "Create mode";
  $("modeDialogHelp").textContent = prior
    ? "Clients using the old ID will need to update. The mode name becomes the client model ID."
    : 'Clients will select this mode by sending its name as the model ID, for example {"model": "Software Engineer"}.';
  $("modeName").value = prior || "";
  $("modeDisplay").value = prior ? ((data.profiles || {})[prior] || {}).display_name || "" : "";
  $("modeDialogError").textContent = "";
  $("modeSubmit").disabled = false;
  $("modeDialog").showModal();
  $("modeName").focus();
}
$("modeName").addEventListener("input", validateModeDialog);
$("modeName").addEventListener("change", validateModeDialog);
$("newProfile").onclick = () => openModeDialog("");
$("renameProfile").onclick = () => {
  if (profile === "auto" && !confirm(
    'Renaming "auto" changes the model ID clients must send. Existing clients using "auto" will break unless they update. Continue?'
  ))
    return;
  openModeDialog(profile);
};
$("modeDismiss").onclick = () => $("modeDialog").close();
$("modeForm").onsubmit = async (e) => {
  e.preventDefault();
  if (!validateModeDialog()) return;
  const name = $("modeName").value.trim();
  const display = $("modeDisplay").value.trim();
  e.submitter.disabled = false;
  try {
    if (modeDialogFrom) {
      await api("profiles/" + encodeURIComponent(modeDialogFrom) + "/rename", "POST", { name });
      if (display !== ((data.profiles || {})[modeDialogFrom] || {}).display_name) {
        await api("profiles/" + encodeURIComponent(name) + "/display-name", "PUT", {
          display_name: display || null,
        });
      }
      profile = name;
      toast("Renamed auto mode");
    } else {
      await api("profiles", "POST", { name });
      profile = name;
      if (display) {
        await api("profiles/" + encodeURIComponent(name) + "/display-name", "PUT", {
          display_name: display,
        });
      }
      toast("Created auto mode " + name);
    }
    $("modeDialog").close();
    await refresh(true);
    await selectMode(profile);
  } catch (error) {
    $("modeDialogError").textContent = error.message;
  } finally {
    e.submitter.disabled = false;
  }
};
$("deleteProfile").onclick = async () => {
  if (
    !confirm(
      'Delete auto mode "' +
        profile +
        '"? Clients sending this model ID will get an error until they switch modes.',
    )
  )
    return;
  try {
    await api("profiles/" + encodeURIComponent(profile), "DELETE");
    profile = "auto";
    await refresh(true);
    await selectMode(profile);
    toast("Auto mode deleted");
  } catch (e) {
    toast(e.message);
  }
};
$("compact").onsubmit = async (event) => {
  event.preventDefault();
  try {
    const values = formValues($("compact"));
    const display = values.display;
    delete values.display;
    delete values.modeid;
    values.layers = Array.from(all("#reasoningLayers fieldset:enabled"), formValues);
    const query = profile && profile !== "auto" ? "?profile=" + encodeURIComponent(profile) : "";
    await api("auto-compact" + query, "PUT", values);
    const current = ((data.profiles || {})[profile] || {}).display_name || "";
    if ((display || "") !== current) {
      try {
        await api("profiles/" + encodeURIComponent(profile || "auto") + "/display-name", "PUT", {
          display_name: display || null,
        });
      } catch (error) {
        // Settings saved; only the display name was rejected (e.g. it matches a model ID).
        toast("Settings saved, but display name rejected: " + error.message);
      }
    }
    await refresh(true);
    await selectMode(profile);
    toast("Saved " + (((data.profiles || {})[profile] || {}).display_name || profile));
  } catch (error) {
    toast(error.message);
  }
};
async function saveImage(reset) {
  if (reset && !confirm("Restore the original image settings?")) return;
  const values = formValues($("images"));
  const submit = $("images").querySelector(".primary");
  submit.disabled = $("resetImage").disabled = true;
  try {
    await api("images", reset ? "DELETE" : "PUT", reset ? undefined : values);
    await refresh(true);
    fillImageSettings();
    toast(reset ? "Restored image settings" : "Saved image settings");
  } catch (error) {
    toast(error.message);
  } finally {
    submit.disabled = false;
    $("resetImage").disabled = !data.image?.custom;
  }
}
$("images").onsubmit = (e) => {
  e.preventDefault();
  saveImage(false);
};
$("resetImage").onclick = () => saveImage(true);
function reveal(show) {
  $("newKey").type = show ? "text" : "password";
  $("revealKey").textContent = show ? "Hide key" : "Show key";
}
function clearKey() {
  $("rotate").reset();
  reveal(false);
}
$("revealKey").onclick = () => reveal($("newKey").type === "password");
$("generateKey").onclick = () => {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  $("newKey").value = $("confirmKey").value =
    "sk-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  reveal(true);
  $("newKey").select();
};
$("rotate").onsubmit = async (e) => {
  e.preventDefault();
  const secret = $("newKey").value;
  if (secret !== $("confirmKey").value) return toast("The keys do not match.");
  if (!confirm("Have you saved your new key? This immediately revokes the previous API key.")) return;
  e.submitter.disabled = true;
  try {
    await api("client-key", "PUT", secret);
    clearKey();
    await refresh(true);
    $("keySource").textContent = "Rotated";
    toast("API key changed. Update your clients.");
  } catch (error) {
    toast(error.message);
  } finally {
    e.submitter.disabled = false;
  }
};
