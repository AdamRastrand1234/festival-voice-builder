"use strict";

const $ = (id) => document.getElementById(id);
const sessionState = { token: "", project: null, voices: [], transcriptOffset: 0, unitOffset: 0,
  exportKind: "transcript", jobStructure: "", variantStructure: "", announced: "", upload: false,
  transcriptDrafts: new Map(), transcriptRequest: 0 };

function node(tag, label, props = {}) {
  const element = document.createElement(tag);
  if (label !== undefined && label !== null) element.textContent = label;
  Object.assign(element, props);
  return element;
}

function button(label, listener) {
  const element = node("button", label, { type: "button" });
  element.addEventListener("click", () => perform(listener));
  return element;
}

function option(value, label) { return node("option", label, { value }); }

function check(value, label, checked = false) {
  const input = node("input", null, { type: "checkbox", value, checked });
  const wrapper = node("label", null, { className: "check" });
  wrapper.append(input, document.createTextNode(label));
  return wrapper;
}

function status(message) {
  if ($("status").textContent === message && !$("status").hidden) return;
  $("status").hidden = !message;
  $("status").textContent = message;
}

function error(message) {
  $("error").hidden = !message;
  $("error").textContent = message || "";
  if (message) {
    const dialog = document.querySelector("dialog[open]");
    if (dialog) {
      let note = dialog.querySelector(".dialog-error");
      if (!note) {
        note = node("p", "", { className: "error dialog-error" });
        note.setAttribute("role", "alert");
        dialog.querySelector("form").append(note);
      }
      note.textContent = message;
    }
  }
}

async function perform(action) {
  try { error(""); return await action(); }
  catch (failure) { error(failure.message || String(failure)); }
}

async function api(path, method = "GET", body = undefined, headers = {}) {
  const options = { method, headers: { ...headers } };
  if (method !== "GET") options.headers["X-FVB-Token"] = sessionState.token;
  if (body instanceof Blob) options.body = body;
  else if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The request could not be completed.");
  return data;
}

function base() { return `/api/voices/${sessionState.project.id}`; }
function labelOf(key) {
  const [method, quality] = key.split("/");
  const name = sessionState.methods[method]?.name ?? "Removed synthesis method";
  const legacyQuality = sessionState.legacyQualityLabels[quality];
  return legacyQuality ? `${name} (${legacyQuality})` : name;
}

async function updateVoices(selected) {
  const list = await api("/api/voices");
  sessionState.voices = list;
  $("voices").replaceChildren(option("", "Choose a voice"), ...list.map((voice) => option(voice.id, voice.name)));
  $("voices").value = selected || "";
}

function resetDialog(id) {
  const dialog = $(id);
  dialog.querySelector(".dialog-error")?.remove();
  dialog.showModal();
  return dialog;
}

async function selectVoice(id) {
  sessionState.project = id ? await api(`/api/voices/${id}`) : null;
  sessionState.jobStructure = "";
  sessionState.variantStructure = "";
  sessionState.announced = "";
  sessionState.transcriptOffset = 0;
  sessionState.unitOffset = 0;
  $("samples").replaceChildren();
  $("transcript").replaceChildren();
  $("units").replaceChildren();
  $("welcome").hidden = !!id;
  $("voice-panel").hidden = !id;
  $("delete").hidden = !id;
  if (!id) { $("page-title").textContent = "Your voices"; return; }
  const data = sessionState.project;
  $("page-title").textContent = data.name;
  $("rename").value = data.name;
  $("language").value = data.language;
  $("device").value = data.device || "auto";
  $("vad").checked = data.vad;
  $("auto-export").checked = !!data.autoExport;
  $("auto-folder-row").hidden = !data.autoExport;
  $("auto-folder").value = data.autoExport?.folder || "";
  $("auto-timestamps").checked = !!data.autoExport?.levels.length;
  renderProject();
  if ($("transcript-details").open) await loadTranscript();
}

function renderProject() {
  const data = sessionState.project;
  if (!data) return;
  const sourceView = data.sources.map((file) => node("li", `${file.name} · ${file.complete ? "Uploaded" : "Upload incomplete"}`));
  $("source-list").replaceChildren(...sourceView);
  const detected = data.prepared?.language;
  const actual = data.prepared?.asr;
  const cuda = data.device === "cuda" || (data.device !== "cpu" && sessionState.cudaAvailable);
  const available = cuda ? sessionState.cudaAvailable : sessionState.asrAvailable;
  let model = `${sessionState.model} · ${cuda ? "NVIDIA CUDA · FP16" : "CPU · INT8"}`;
  if (!available) model += " · installation incomplete";
  if (actual) model += ` · Last transcription (${actual.model || sessionState.model}, ${actual.device.toUpperCase()}, ${actual.precision.toUpperCase()})`;
  if (detected) model += ` · ${languageName(detected)} · ${data.prepared.clips} training clips`;
  $("model-info").textContent = model;
  const active = data.jobs.some((job) => ["queued", "running", "paused", "pausing", "cancelling"].includes(job.state));
  $("show-build").disabled = active || sessionState.upload || !data.sources.some((source) => source.complete);
  $("prepare").disabled = $("show-build").disabled;
  $("save-settings").disabled = active || sessionState.upload;
  $("sources").disabled = active;
  $("rename-save").disabled = active || sessionState.upload;
  $("delete").disabled = active || sessionState.upload;
  renderJobs(data.jobs);
  renderVariants(data);
  updateTranscriptSave();
}

function renderJobs(jobs) {
  const structure = jobs.map(({ id, state, detail, result, variant }) => [id, state, detail, result, variant]);
  const next = JSON.stringify(structure);
  if (next !== sessionState.jobStructure && !$("jobs").contains(document.activeElement)) {
    sessionState.jobStructure = next;
    const elements = [];
    for (const job of jobs.slice(0, 8)) {
      const card = node("article", null, { className: "job" });
      const title = { build: "Voice build", prepare: "Transcript preparation", export: "Export", units: "Audio unit export" }[job.action];
      card.append(node("h3", title), node("p", job.state, { className: "state" }));
      if (job.state !== "cancelled") card.append(node("p", job.stage, { id: `stage-${job.id}` }));
      if (["queued", "running", "pausing", "cancelling"].includes(job.state) ||
          (["build", "prepare"].includes(job.action) && job.state !== "cancelled")) {
        const progress = node("progress", null, { id: `progress-${job.id}`, max: 100 });
        progress.setAttribute("aria-label", title + " progress");
        const percentage = node("span", null, { id: `percent-${job.id}` });
        percentage.setAttribute("aria-hidden", "true");
        card.append(progress, percentage);
      }
      if (job.detail) card.append(node("p", job.detail, { className: "muted" }));
      if (job.state === "completed" && typeof job.result === "string") card.append(node("p", job.result));
      if (job.result?.failed && Object.keys(job.result.failed).length) {
        const failures = node("ul");
        for (const [key, detail] of Object.entries(job.result.failed)) failures.append(node("li", `${labelOf(key)} ${detail}`));
        card.append(failures);
      }
      if (job.result?.folder) card.append(node("p", `${job.result.count} audio files saved in ${job.result.folder}`));
      if (job.action === "build" && job.settings.variants?.length) {
        const breakdown = node("details");
        const variants = node("ul");
        for (const key of job.settings.variants) {
          let state = job.result?.completed?.includes(key) ? "ready" :
            job.result?.review?.includes(key) ? "needs listening review" :
            job.result?.failed?.[key] ? "failed" : job.state;
          if (["queued", "running", "pausing", "paused", "cancelling", "cancelled"].includes(job.state)) {
            const stored = sessionState.project.variants[key]?.state;
            state = stored === "ready" ? "ready" : stored === "review" ? "needs listening review" :
              stored === "failed" && key !== job.variant ? "failed" :
              key === job.variant || job.state === "cancelled" ? job.state : "queued";
          }
          variants.append(node("li", `${labelOf(key)} · ${state}`));
        }
        breakdown.append(node("summary", "Selected variants"), variants);
        card.append(breakdown);
      }
      const actions = node("div", null, { className: "actions" });
      const available = { queued: ["Pause", "Cancel"], running: ["Pause", "Cancel"], paused: ["Resume", "Cancel"],
        pausing: ["Cancel"], failed: ["Resume"] }[job.state] || [];
      for (const operation of available) actions.append(button(`${operation} ${title.toLowerCase()}`, async () => {
        await api(`/api/jobs/${job.id}/control`, "POST", { operation: operation.toLowerCase() });
        $("work-title").setAttribute("tabindex", "-1");
        $("work-title").focus();
        await refresh();
      }));
      card.append(actions);
      const log = node("details");
      log.append(node("summary", "Job log"), node("pre", ""));
      log.addEventListener("toggle", () => {
        if (log.open) perform(async () => { log.lastChild.textContent = (await api(`/api/jobs/${job.id}/log`)).log; });
      });
      card.append(log);
      elements.push(card);
    }
    $("jobs").replaceChildren(...(elements.length ? elements : [node("p", "No builds started.")]));
  }
  for (const job of jobs) {
    const current = $(`stage-${job.id}`);
    const progress = $(`progress-${job.id}`);
    const percentage = $(`percent-${job.id}`);
    if (current) {
      const method = job.variant && job.state === "running" && sessionState.methods[job.variant.split("/")[0]]?.name;
      const variant = job.settings.variants?.indexOf(job.variant);
      const stage = method && variant >= 0 && !job.stage.includes(method)
        ? `${method} (${variant + 1}/${job.settings.variants.length}) · ${job.stage}` : job.stage;
      const count = job.total > 0
        ? ` · ${job.done ?? 0}/${job.total}${job.metrics?.unit ? " " + job.metrics.unit : ""}` : "";
      const best = job.metrics?.unit === "epochs" && job.metrics.best_epoch
        ? ` · Best epoch ${job.metrics.best_epoch} (validation error ${job.metrics.best_rmse})` : "";
      current.textContent = stage + count + best;
    }
    if (progress) {
      const percent = job.state === "completed" ? 100 : Number.isFinite(job.percent) ? job.percent :
        job.total > 0 ? 100 * (job.done || 0) / job.total :
        ["build", "prepare"].includes(job.action) ? 0 : null;
      if (percent === null) {
        progress.removeAttribute("value");
        percentage.textContent = "";
      } else {
        progress.value = Math.min(100, Math.max(0, percent));
        percentage.textContent = `${Math.floor(progress.value)}%`;
      }
    }
  }
  if (jobs[0] && ["completed", "failed", "cancelled", "paused"].includes(jobs[0].state)) {
    const key = `${jobs[0].id}/${jobs[0].state}`;
    if (key !== sessionState.announced) {
      sessionState.announced = key;
      const result = jobs[0].result;
      let message = `Job ${jobs[0].state}.`;
      if (result?.failed && Object.keys(result.failed).length) message += " Some variants failed.";
      if (result?.review?.length) message += ` ${result.review.length} variants need listening review.`;
      status(message);
    }
  }
}

function renderVariants(data) {
  const stored = JSON.stringify([data.variants, data.default]);
  if (sessionState.variantStructure === stored) return;
  if ([$("variants-table"), $("talk-variants"), $("unit-variant")].some((el) => el.contains(document.activeElement))) return;
  sessionState.variantStructure = stored;
  const ready = Object.entries(data.variants).filter(([, voice]) => voice.state === "ready");
  const playable = Object.entries(data.variants).filter(([, voice]) => ["ready", "review"].includes(voice.state));
  const unitVoices = ready.filter(([, voice]) => sessionState.methods[voice.method].units);
  const checked = new Set([...$("talk-variants").querySelectorAll("input:checked")].map((element) => element.value));
  const selected = data.default && ready.some(([key]) => key === data.default) ? data.default : playable[0]?.[0];
  $("talk-variants").replaceChildren(...(playable.length ? playable.map(([key, voice]) =>
    check(key, labelOf(key) + (voice.state === "review" ? " · Needs listening review" : ""),
    checked.size ? checked.has(key) : key === selected)) : [node("p", "Build a voice variant to enable synthesis.")]));
  $("talk").disabled = !playable.length;
  $("unit-variant").replaceChildren(...unitVoices.map(([key]) => option(key, labelOf(key))));
  $("unit-export").disabled = !unitVoices.length;
  $("unit-status").textContent = !unitVoices.length ? "There are no ready voices with a recorded unit database." :
    `${unitVoices.map(([key]) => labelOf(key)).join(", ")} contain recorded units.` +
    (ready.length > unitVoices.length ? " The remaining ready variants use acoustic parameters." : "");
  const existing = Object.entries(data.variants);
  if (!existing.length) { $("variants-table").replaceChildren(node("p", "No variants have been trained.")); return; }
  const wrapper = node("div", null, { className: "table" });
  const table = node("table");
  const headers = node("tr");
  for (const value of ["Variant", "Status", "Actions"]) {
    const header = node("th", value); header.scope = "col"; headers.append(header);
  }
  const head = node("thead"); head.append(headers); table.append(head);
  const rows = node("tbody");
  for (const [key, voice] of existing) {
    const row = node("tr");
    const name = node("th", labelOf(key)); name.scope = "row";
    const state = node("td", (voice.state === "review" ? "Needs listening review" : voice.state) +
      (data.default === key && voice.state === "ready" ? " · Default" : "") +
      (voice.installed && voice.state === "ready" ? " · NVDA" : ""));
    const training = voice.metrics?.hybrid_training;
    if (training) {
      const summary = training.epochs_trained < training.epoch_limit ? "Stopped early after" : "Completed";
      state.append(node("p", `${summary} ${training.epochs_trained} of ${training.epoch_limit} epochs. ` +
        `Using epoch ${training.best_epoch}. Validation error (RMSE) ${training.validation_rmse.toFixed(4)} ` +
        `on ${training.validation_clips} held-out clips.`));
    }
    const actions = node("td");
    if (voice.state === "ready") {
      actions.append(button(`Make ${labelOf(key)} the default`, () => manage("default", key)),
        button(`${voice.installed ? "Disable" : "Enable"} ${labelOf(key)} in NVDA`, () => manage("nvda", key, { enabled: !voice.installed })));
    }
    if (voice.state === "review") {
      const listening = node("details");
      listening.append(node("summary", "Check intelligibility"));
      if (voice.metrics?.intelligibility) {
        const check = voice.metrics.intelligibility;
        listening.append(node("p", `Expected reading “${check.reference}”`),
          node("p", `The recognizer heard “${check.recognized || "no words"}”`));
      }
      const audio = node("audio", null, { controls: true, preload: "none", src: `${base()}/proof?variant=${encodeURIComponent(key)}` });
      audio.setAttribute("aria-label", `Verification sample for ${labelOf(key)}`);
      listening.append(audio, button("Confirm the sample is intelligible", () =>
        askConfirm("Confirm intelligibility", "Confirm that you listened to and understood the verification sample.",
          false, () => manage("confirm-listening", key, { confirm: true }))));
      actions.append(listening);
    }
    actions.append(button(`Rebuild ${labelOf(key)}`, () => openBuild([voice.method])),
      button(`Remove ${labelOf(key)}`, () => askConfirm("Remove variant", `Remove ${labelOf(key)} from this voice?`,
        false, () => manage("delete", key, { confirm: true }))));
    row.append(name, state, actions);
    rows.append(row);
  }
  table.append(rows); wrapper.append(table); $("variants-table").replaceChildren(wrapper);
}

async function refresh() {
  const id = sessionState.project?.id;
  if (!id) return;
  const latest = await api(`/api/voices/${id}`);
  if (sessionState.project?.id !== id) return;
  const hadTranscript = !!sessionState.project.prepared;
  sessionState.project = latest;
  renderProject();
  if (!hadTranscript && latest.prepared && $("transcript-details").open) await loadTranscript();
}

async function uploadFiles() {
  if (sessionState.upload) return;
  const files = [...$("sources").files];
  if (!files.length) return;
  const projectPath = base();
  sessionState.upload = true;
  renderProject();
  try {
    for (const file of files) {
      const sampleSize = Math.min(file.size, 65536);
      const sample = new Blob([file.slice(0, sampleSize), file.slice(Math.max(0, file.size - sampleSize))]);
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", await sample.arrayBuffer()));
      const fingerprint = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
      const source = await api(`${projectPath}/sources`, "POST", { name: file.name, length: file.size, fingerprint });
      let offset = (await api(`${projectPath}/sources/${source.id}/offset`)).offset;
      $("upload-progress").hidden = false;
      $("upload-progress").value = 100 * offset / file.size;
      while (offset < file.size) {
        const chunk = file.slice(offset, offset + sessionState.uploadChunk);
        const uploaded = await api(`${projectPath}/sources/${source.id}?offset=${offset}`, "PUT", chunk);
        if (offset === uploaded.offset) throw new Error("The upload made no progress. Select the same file to resume.");
        offset = uploaded.offset;
        $("upload-progress").value = 100 * offset / file.size;
        $("upload-text").textContent = `${file.name} · ${Math.floor(offset / file.size * 100)}%`;
      }
    }
    status(`${files.length} ${files.length === 1 ? "file" : "files"} uploaded.`);
    $("sources").value = "";
  } finally {
    sessionState.upload = false;
    await refresh();
  }
}

function languageName(code) {
  return new Intl.DisplayNames(["en"], { type: "language" }).of(code);
}

async function saveSettings() {
  const autoExport = $("auto-export").checked ? { folder: $("auto-folder").value.trim(), levels:
    $("auto-timestamps").checked ? ["segment", "word", "token", "phone"] : [] } : null;
  await api(base(), "PATCH", { language: $("language").value, device: $("device").value,
    vad: $("vad").checked, autoExport });
  await refresh(); status("Preparation settings saved.");
}

function openBuild(selection = []) {
  sessionState.retrain = selection;
  const controls = [];
  for (const [method, metadata] of Object.entries(sessionState.methods)) {
    const choice = check(method, metadata.name, selection.includes(method));
    choice.firstChild.addEventListener("change", updateBuildSelection);
    controls.push(choice);
  }
  $("models").replaceChildren(...controls);
  $("preset").replaceChildren(option("", "Choose a saved combination"),
    ...Object.keys(sessionState.project.presets).map((name) => option(name, name)));
  const complete = sessionState.project.sources.filter((source) => source.complete);
  const gib = (value) => (value / 1024 ** 3).toFixed(2);
  $("build-resources").textContent = `${gib(complete.reduce((sum, source) => sum + source.length, 0))} GiB of source files. ` +
    `${gib(sessionState.project.free)} GiB free in project storage. Allow additional space for prepared audio and model data. ` +
    "As a planning estimate, 40 hours of mono training WAV requires about 5.9 GiB before model files.";
  updateBuildSelection();
  resetDialog("build-dialog");
}

const choices = () => [...$("models").querySelectorAll("input:not(:disabled)")];
const selectedMethods = () => choices().filter((input) => input.checked).map((input) => input.value);

function updateBuildSelection() {
  const selected = selectedMethods();
  $("build-selection").textContent = `${selected.length} selected` + (selected.length ? `. ${selected.map(labelOf).join(", ")}` : ".");
  $("hybrid-info").hidden = !selected.includes("hybrid");
  $("unit-search-info").hidden = !selected.some(method => ["clunits", "multisyn", "hybrid"].includes(method));
  $("build-form").querySelector('button[type="submit"]').disabled = !selected.length;
}

async function enqueue(action, fields = {}) {
  await api(`${base()}/work`, "POST", { action, ...fields });
  await refresh();
  status("Job queued.");
}

async function manage(operation, variant, fields = {}) {
  await api(`${base()}/variants`, "POST", { operation, variant, ...fields });
  await refresh(); status("Voice settings updated.");
}

function audioControls(url, label, allowDownload) {
  const audio = node("audio", null, { src: url, preload: "none" });
  const container = node("div", null, { className: "actions" });
  const play = button("Play", async () => { for (const other of document.querySelectorAll("audio")) if (other !== audio) other.pause(); await audio.play(); });
  play.setAttribute("aria-label", `Play ${label}`);
  const stop = button("Stop", () => { audio.pause(); audio.currentTime = 0; });
  stop.setAttribute("aria-label", `Stop ${label}`);
  container.append(audio, play, stop);
  if (allowDownload) {
    const download = node("a", "Download WAV", { href: url + (url.includes("?") ? "&" : "?") + "download=true" });
    download.setAttribute("aria-label", `Download WAV for ${label}`);
    container.append(download);
  }
  return container;
}

async function speak() {
  const text = $("talk-text").value.trim();
  const path = base();
  const selection = [...$("talk-variants").querySelectorAll("input:checked")].map((input) => input.value);
  if (!text || !selection.length) throw new Error("Enter text and choose at least one ready variant.");
  $("talk").disabled = true;
  $("samples").replaceChildren();
  const failures = [];
  try {
    for (const key of selection) {
      status(`Synthesizing ${labelOf(key)}.`);
      try {
        const sample = await api(`${path}/speak`, "POST", { text, variant: key });
        if (path !== base()) return;
        const card = node("article", null, { className: "sample" });
        const { seconds, splices, crossfade_percent: blended, max_candidates: peak } = sample.metrics;
        const joins = Number.isFinite(blended) ? ` · ${splices} joins · ${blended}% of samples crossfaded` : "";
        const search = Number.isFinite(peak) ? ` · Up to ${peak.toLocaleString()} candidates per step in this sample` : "";
        card.append(node("h3", labelOf(key)), node("p", `${seconds.toFixed(1)} seconds${joins}${search}`),
          audioControls(`${path}/samples/${sample.id}`, labelOf(key), true));
        $("samples").append(card);
      } catch (failure) { failures.push(`${labelOf(key)} ${failure.message}`); }
    }
    status("Synthesis finished.");
    if (failures.length) throw new Error(failures.join(" "));
  } finally { $("talk").disabled = false; }
}

function updateTranscriptSave() {
  const project = sessionState.project;
  const draft = sessionState.transcriptDrafts.get(project?.id);
  const count = draft?.edits.size || 0;
  $("save-transcript").disabled = !count || Boolean(draft.saving) ||
    project.jobs.some((job) => ["queued", "running", "paused", "pausing", "cancelling"].includes(job.state));
  const label = $("transcript-drafts");
  const message = count ? `${count} unsaved ${count === 1 ? "correction" : "corrections"}` : "";
  if (label.textContent !== message) label.textContent = message;
  label.hidden = !count;
  for (const field of $("transcript").querySelectorAll("textarea")) field.readOnly = Boolean(draft?.saving);
}

async function saveTranscript() {
  const id = sessionState.project.id;
  const draft = sessionState.transcriptDrafts.get(id);
  if (!draft?.edits.size || draft.saving) return;
  draft.saving = true;
  updateTranscriptSave();
  try {
    const edits = [...draft.edits].map(([clip, text]) => ({ clip, text }));
    await api(`/api/voices/${id}/transcript`, "PATCH", { revision: draft.revision, edits });
    sessionState.transcriptDrafts.delete(id);
    if (sessionState.project?.id === id) {
      await refresh();
      await loadTranscript();
      status(`Saved ${edits.length} transcript ${edits.length === 1 ? "correction" : "corrections"}.`);
    }
  } finally {
    draft.saving = false;
    updateTranscriptSave();
  }
}

async function loadTranscript() {
  const id = sessionState.project?.id;
  if (!id) return;
  const offset = sessionState.transcriptOffset;
  const request = ++sessionState.transcriptRequest;
  const path = `/api/voices/${id}`;
  const result = await api(`${path}/transcript?offset=${offset}`);
  if (sessionState.project?.id !== id || request !== sessionState.transcriptRequest) return;
  if (!result.total) { $("transcript").replaceChildren(node("p", "Prepare a transcript to review the clips.")); return; }
  const content = [];
  const pagination = node("div", null, { className: "actions" });
  pagination.append(node("p", `Clips ${offset + 1}–${offset + result.clips.length} of ${result.total}`));
  if (offset) pagination.append(button("Previous clips", async () => { sessionState.transcriptOffset -= 30; await loadTranscript(); $("transcript").focus(); }));
  if (offset + 30 < result.total) pagination.append(button("Next clips", async () => { sessionState.transcriptOffset += 30; await loadTranscript(); $("transcript").focus(); }));
  content.push(pagination);
  for (const [index, clip] of result.clips.entries()) {
    const card = node("div", null, { className: "clip" });
    const draft = sessionState.transcriptDrafts.get(id);
    const field = node("textarea", clip.text, { id: `clip-${clip.id}`, rows: 2,
      value: draft?.edits.get(clip.id) ?? clip.text, readOnly: Boolean(draft?.saving) });
    const label = node("label", `Clip ${offset + index + 1} transcript`, { htmlFor: field.id });
    const actions = node("div", null, { className: "actions" });
    field.addEventListener("input", () => {
      const current = sessionState.transcriptDrafts.get(id) || { revision: result.revision, edits: new Map() };
      if (field.value === clip.text) current.edits.delete(clip.id);
      else current.edits.set(clip.id, field.value);
      if (current.edits.size) sessionState.transcriptDrafts.set(id, current);
      else sessionState.transcriptDrafts.delete(id);
      updateTranscriptSave();
    });
    actions.append(audioControls(`${path}/clips/${clip.id}`, `clip ${offset + index + 1}`, false));
    card.append(label, field, actions); content.push(card);
  }
  $("transcript").tabIndex = -1;
  $("transcript").replaceChildren(...content);
  updateTranscriptSave();
}

function showExport(kind) {
  if (kind !== "units" && !sessionState.project.prepared) throw new Error("Prepare this voice first.");
  sessionState.exportKind = kind;
  $("export-title").textContent = { transcript: "Export Transcript", dataset: "Export LJSpeech Dataset", units: "Export All Audio Units" }[kind];
  $("export-types").hidden = kind !== "transcript";
  $("timestamp-levels").hidden = kind !== "transcript" || !$("export-form").querySelector('[value="timed"]').checked;
  resetDialog("export-dialog");
}

async function browse(target) {
  const result = await api("/api/folder", "POST", {});
  if (result.folder) $(target).value = result.folder;
  $(target).focus();
}

function showHtk({ job, installed }) {
  sessionState.htk = job;
  const busy = ["queued", "running", "pausing", "paused", "cancelling"].includes(job?.state);
  $("htk-import").disabled = busy || sessionState.htkUploading;
  $("htk-resume").hidden = job?.state !== "paused";
  $("htk-cancel").hidden = job?.state !== "paused";
  const stage = job?.state === "paused" ? "HTK installation paused." :
    busy ? job.stage : job?.state === "failed" ? "HTK import failed." : "";
  const current = installed ? `Cambridge HTK ${installed.version} acoustic tools are installed.` : "";
  const message = [stage, current].filter(Boolean).join(" ");
  if ($("htk-status").textContent !== message) $("htk-status").textContent = message;
  const detail = job?.state === "failed" ? job.detail : "";
  $("htk-error").hidden = !detail;
  if ($("htk-error").textContent !== detail) $("htk-error").textContent = detail;
}

async function refreshHtk() { showHtk(await api("/api/htk")); }

async function submitHtk() {
  if (sessionState.htkUploading) return;
  sessionState.htkUploading = true;
  $("htk-import").disabled = true;
  try {
    await api("/api/htk", "POST", $("htk-file").files[0], { "X-FVB-HTK-License": "accepted" });
    $("htk-form").reset();
  } finally {
    sessionState.htkUploading = false;
    await refreshHtk();
  }
}

let confirmAction;
function askConfirm(title, message, requireName, action) {
  $("confirm-title").textContent = title;
  $("confirm-text").textContent = message;
  $("confirm-entry").hidden = !requireName;
  $("confirm-name").required = requireName;
  $("confirm-name").value = "";
  confirmAction = action;
  resetDialog("confirm-dialog");
}

async function loadUnits() {
  const variant = $("unit-variant").value;
  if (!variant) { $("units").replaceChildren(node("p", "There is no recorded unit collection to play.")); return; }
  const offset = sessionState.unitOffset;
  const query = new URLSearchParams({ variant, phone: $("unit-phone").value.trim(), offset: String(offset) });
  const result = await api(`${base()}/units?${query}`);
  const list = node("ul");
  for (const unit of result.units) {
    const item = node("li", `${unit.label} · ${unit.source} · ${unit.first.toFixed(3)} s`);
    item.append(audioControls(`${base()}/units/${unit.index}?variant=${encodeURIComponent(variant)}`, `unit ${unit.index} ${unit.label}`, false));
    list.append(item);
  }
  const pagination = node("div", null, { className: "actions" });
  if (offset) pagination.append(button("Previous units", async () => { sessionState.unitOffset -= 30; await loadUnits(); $("units").focus(); }));
  if (result.more) pagination.append(button("Next units", async () => { sessionState.unitOffset += 30; await loadUnits(); $("units").focus(); }));
  $("units").tabIndex = -1;
  $("units").replaceChildren(node("p", result.units.length ? `Showing ${result.units.length} matching units` : "No matching units."), list, pagination);
}

function bind(id, event, task) {
  $(id).addEventListener(event, (e) => { if (event === "submit") e.preventDefault(); perform(() => task(e)); });
}

async function setup() {
  Object.assign(sessionState, await api("/api/session"));
  let connection = new EventSource("/api/browser");
  window.addEventListener("pagehide", () => connection.close());
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) connection = new EventSource("/api/browser");
  });
  $("language").replaceChildren(option("auto", "Detect automatically"),
    ...sessionState.languages.map((code) => option(code, languageName(code))).sort((a, b) => a.text.localeCompare(b.text)));
  $("device").querySelector('[value="cuda"]').disabled = !sessionState.cudaAvailable;
  for (const cancel of document.querySelectorAll("[data-close]")) cancel.addEventListener("click", () => cancel.closest("dialog").close());
  bind("new-voice", "click", () => { $("voice-name").value = ""; resetDialog("create-dialog"); });
  bind("create-form", "submit", async () => {
    const project = await api("/api/voices", "POST", { name: $("voice-name").value });
    $("create-dialog").close(); await updateVoices(project.id); await selectVoice(project.id); $("sources").focus();
    status(`Voice ${project.name} created.`);
  });
  bind("voices", "change", async (e) => { await selectVoice(e.target.value); status(""); });
  bind("sources", "change", uploadFiles);
  bind("auto-export", "change", () => { $("auto-folder-row").hidden = !$("auto-export").checked; });
  bind("browse-auto", "click", () => browse("auto-folder"));
  bind("save-settings", "click", saveSettings);
  bind("prepare", "click", () => enqueue("prepare"));
  bind("show-build", "click", () => openBuild());
  bind("all-methods", "click", () => { choices().forEach((input) => { input.checked = true; }); updateBuildSelection(); });
  bind("clear-methods", "click", () => { choices().forEach((input) => { input.checked = false; }); updateBuildSelection(); });
  bind("load-preset", "click", () => {
    const keys = sessionState.project.presets[$("preset").value] || [];
    const methods = new Set(keys.map((key) => key.split("/")[0]));
    choices().forEach((input) => { input.checked = methods.has(input.value); }); updateBuildSelection();
  });
  bind("save-preset", "click", async () => {
    const name = $("preset-name").value.trim();
    await manage("preset", null, { name, variants: selectedMethods() });
    $("preset").replaceChildren(...Object.keys(sessionState.project.presets).map((key) => option(key, key)));
    $("preset").value = name;
  });
  bind("build-form", "submit", async () => {
    const variants = selectedMethods().map((method) => ({ method }));
    await enqueue("build", { variants, retrain: sessionState.retrain }); $("build-dialog").close();
  });
  bind("talk", "click", speak);
  bind("htk-settings", "toggle", () => { if ($("htk-settings").open) return refreshHtk(); });
  bind("htk-form", "submit", submitHtk);
  for (const operation of ["resume", "cancel"]) {
    bind(`htk-${operation}`, "click", async () => {
      await api(`/api/jobs/${sessionState.htk.id}/control`, "POST", { operation });
      await refreshHtk();
    });
  }
  bind("nvda-on", "click", () => manage("nvda-all", null, { enabled: true }));
  bind("nvda-off", "click", () => manage("nvda-all", null, { enabled: false }));
  bind("transcript-details", "toggle", () => { if ($("transcript-details").open) return loadTranscript(); });
  bind("save-transcript", "click", saveTranscript);
  bind("open-transcript-export", "click", () => showExport("transcript"));
  bind("open-dataset-export", "click", () => showExport("dataset"));
  bind("unit-export", "click", () => showExport("units"));
  bind("unit-listen", "toggle", () => { if ($("unit-listen").open) return loadUnits(); });
  bind("unit-filter", "submit", () => { sessionState.unitOffset = 0; return loadUnits(); });
  bind("browse", "click", () => browse("destination"));
  bind("export-types", "change", () => { $("timestamp-levels").hidden = !$("export-form").querySelector('[value="timed"]').checked; });
  bind("export-form", "submit", async () => {
    const kind = sessionState.exportKind;
    const options = $("timestamp-levels");
    const levels = options.hidden ? [] : [...options.querySelectorAll("input:checked")].map((input) => input.value);
    if (!options.hidden && !levels.length) throw new Error("Select one or more timestamp levels.");
    await enqueue(kind === "units" ? "units" : "export", { folder: $("destination").value.trim(),
      kind: kind === "units" ? "transcript" : kind, levels });
    $("export-dialog").close();
  });
  bind("rename-save", "click", async () => {
    const id = sessionState.project.id;
    await api(base(), "PATCH", { name: $("rename").value }); await updateVoices(id); await selectVoice(id);
    status("Voice renamed.");
  });
  bind("delete", "click", () => {
    const { id, name } = sessionState.project;
    askConfirm("Delete Voice", `Delete ${name}, its training material and all its variants from the app and NVDA?`, false,
      async () => {
        await api(`/api/voices/${id}`, "DELETE", { confirm: name });
        sessionState.transcriptDrafts.delete(id);
        await updateVoices(); await selectVoice(""); status("Voice and all variants deleted.");
        return sessionState.voices.length ? $("voices") : $("new-voice");
      });
  });
  bind("confirm-form", "submit", async () => {
    const focus = await confirmAction();
    $("confirm-dialog").close();
    if (focus instanceof HTMLElement) focus.focus();
  });
  await updateVoices();
  if (sessionState.voices.length === 1) { const only = sessionState.voices[0].id; $("voices").value = only; await selectVoice(only); }
  let refreshing = false;
  setInterval(async () => {
    if (refreshing || document.hidden) return;
    refreshing = true;
    try {
      await Promise.allSettled([
        sessionState.project && refresh(),
        $("htk-settings").open && refreshHtk()
      ]);
    }
    finally { refreshing = false; }
  }, 2500);
}

perform(setup);
