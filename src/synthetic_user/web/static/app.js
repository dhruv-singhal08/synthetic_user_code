"use strict";
// Synthetic User web UI (D199, D201, D211): workflow pages + test report over the JSON API.
// Metrics are chosen per run in the Evaluation tab (no evaluation profiles); the metric catalog,
// labels and statuses come from the server (/api/config, the run's frozen metric_config).
// All data is inserted with textContent / DOM nodes (never innerHTML): inputs are untrusted.

const STEPS = ["scenarios", "questions", "execute", "evaluate"];
const VIEWS = ["setup", "evaluation", "connect", "run", "report"];
const NON_SCORED_LABELS = {
  not_applicable: "n/a", cannot_generate: "no expectation", evidence_unavailable: "no evidence",
  inconclusive: "?", evaluation_error: "error", unavailable: "unavailable", not_enabled: "off",
};
const SEVERITY_RANK = { low: 1, medium: 2, high: 3, critical: 4 };
const OUTCOME_LABELS = { answered: "answered", clarification: "asked to clarify", denied: "declined", error: "error", timeout: "timed out" };
const SOURCE_LABELS = { persona: "Persona", product: "Product description", reference: "Reference data", reference_guide: "Usage instructions", custom_metrics: "Custom metric workbook" };

const state = {
  config: null, samples: {}, personaSource: "sample", useReference: false, instructionsSource: "none", uploads: {},
  questionComplexity: "", selectedMetrics: new Set(), contextSource: "response_field", removeSavedWorkbook: false,
  runId: null, run: null, rows: [], scenarios: [], packs: [], evaluations: [], executions: [], kpis: null, issues: null,
  questions: [], metricConfig: null, metricIds: [], nodeReport: null, rca: null, nodeCatalogText: null,
  nodeColumns: [], nodeRows: {}, nodeDetails: false, nodeContractFile: null,
  filter: "all", filterIds: null, filterLabel: "", search: "", allColumns: false, breakdownBy: "by_task_type", busy: false,
  contractSource: "upload", contractFile: null, recent: [],
};

// --- helpers ----------------------------------------------------------------------------------
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "ic");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}
const human = (v) => String(v || "").replaceAll("_", " ");
const pill = (text, cls) => el("span", { class: `pill pill-${cls}`, text: human(text) });
const verdictPill = (v) => pill(v === "recorded_only" ? "not judged" : v || "—", v || "none");
// Evidence the judges saw only in part (D262): a badge next to the verdict and a warning on top
// of the evaluation. Warning only; the verdict is unchanged. Earlier evaluations have none.
const evidenceCuts = (ev) => (ev && ev.evidence_cuts) || [];
const cutBadge = (ev) => (evidenceCuts(ev).length ? pill("evidence cut", "warn") : null);
const cutCallout = (ev) => (evidenceCuts(ev).length
  ? callout("warn", "Evidence was cut before judging.", `The judge saw only the first part of: ${evidenceCuts(ev).join(", ")}. Check this verdict; the limit is evaluation.artifact_max_chars.`)
  : null);
const rowEvaluation = (row) => state.evaluations.find((e) => e.question_id === row.question_id);
const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const ms = (v) => (v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
const when = (iso) => { try { return new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }); } catch (err) { return iso; } };
const fileName = (source) => (source || "").replace(/^uploaded: /, "");
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
function metricDef(m) {
  const frozen = state.metricConfig && state.metricConfig.definitions.find((d) => d.metric_id === m);
  if (frozen) return { label: frozen.display_name, help: frozen.description, category: frozen.category };
  const builtin = state.config && state.config.metric_catalog.find((d) => d.id === m);
  if (builtin) return { label: builtin.display_name, help: builtin.description, category: builtin.category };
  const kpi = state.kpis && state.kpis.metrics.find((x) => x.metric === m);
  return { label: (kpi && kpi.display_name) || human(m), help: "", category: kpi ? kpi.category : "" };
}
const metricLabel = (m) => metricDef(m).label;
const list = (items) => (items && items.length ? el("ul", {}, items.map((i) => el("li", {}, i))) : el("span", { class: "muted", text: "—" }));
// CSV cells list several items as "• item" lines (items may span lines, e.g. SQL).
const split = (value) => {
  const text = (value || "").trim();
  if (!text) return [];
  if (!text.startsWith("• ")) return [text];
  return text.slice(2).split(/\n• /).map((item) => item.trim()).filter(Boolean);
};
// The question's Evaluation Context cells: success_criteria ("C1: ..." bullets), reference_spec
// (JSON: pack id, requirements, items, rules) and metric_mapping (JSON, per metric).
const jsonCell = (value) => {
  try { return JSON.parse(value || "{}") || {}; } catch (err) { return {}; }
};
const mappingLines = (row) => Object.entries(jsonCell(row.metric_mapping)).map(([id, m]) => {
  const parts = [...(m.criteria || []), ...(m.reference_requirements || [])];
  const x = m.expectation;
  const expectation = x == null ? "" : ` · expectation ${x.status ? `${human(x.status)}${x.reason ? ` (${x.reason})` : ""}` : JSON.stringify(x)}`;
  const rules = (m.available_rules || []).length ? ` · ${m.available_rules.length} available rule(s), applied only where they concern the question` : "";
  return `${metricLabel(id)} (${human(m.comparison_basis || "")}): ${parts.length ? parts.join(", ") : "no mapped requirement"}${rules}${expectation}`;
});
const specItems = (row) => {
  const spec = jsonCell(row.reference_spec);
  return [...(spec.items || []), ...(spec.rules || [])];
};
function kvList(entries) {
  const dl = el("dl", { class: "kv-list" });
  for (const [k, v] of entries) {
    if (v == null || v === "" || (Array.isArray(v) && !v.length)) continue;
    dl.append(el("dt", { text: k }), el("dd", {}, Array.isArray(v) ? list(v) : v));
  }
  return dl;
}
function callout(kind, title, body, action) {
  const name = kind === "info" ? "info" : "warn";
  return el("div", { class: `callout callout-${kind}` }, icon(name),
    el("div", { class: "callout-body" }, title ? el("b", { text: title }) : null, body ? el("div", {}, body) : null), action || null);
}

function log(message, isError = false) {
  $("#log").prepend(el("div", { class: isError ? "err" : "", text: `${new Date().toLocaleTimeString()}  ${message}` }));
}
function toast(message, kind = "info") {
  const node = el("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" }, icon(kind === "error" ? "warn" : "check"), el("div", { text: message }));
  $("#toasts").append(node);
  setTimeout(() => node.remove(), kind === "error" ? 9000 : 4000);
}
async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : body.detail ? JSON.stringify(body.detail) : `HTTP ${response.status}`);
  return body;
}
const postJson = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
const putJson = (path, data) => api(path, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

async function withBusy(label, fn) {
  state.busy = true;
  $("#busy-line").classList.add("on");
  updateUi();
  try { await fn(); } catch (err) { log(`${label} failed: ${err.message}`, true); toast(`${label} failed: ${err.message}`, "error"); }
  finally { state.busy = false; $("#busy-line").classList.remove("on"); renderEvaluation(); updateUi(); }
}

// --- views ------------------------------------------------------------------------------------
function showView(name, { scroll = true } = {}) {
  const view = VIEWS.includes(name) ? name : "setup";
  for (const node of $$(".view")) node.classList.toggle("active", node.dataset.view === view);
  for (const node of $$("[data-nav]")) {
    node.classList.toggle("active", node.dataset.nav === view);
    if (node.dataset.nav === view) node.setAttribute("aria-current", "page"); else node.removeAttribute("aria-current");
  }
  if (location.hash !== `#${view}`) history.replaceState(null, "", `${location.pathname}${location.search}#${view}`);
  if (scroll) window.scrollTo({ top: 0 });
}

// --- inputs -----------------------------------------------------------------------------------
function previewOf(kind, d) {
  if (kind === "persona") {
    const expertise = Object.entries(d.expertise || {}).filter(([k]) => k !== "notes").map(([k, v]) => `${human(k)}: ${v}`);
    const prefs = d.question_preferences || {};
    const questionStyle = [`complexity ${prefs.complexity || "mixed"}`, `ambiguity ${prefs.ambiguity || "config default"}`, prefs.follow_up_questions ? "asks follow-ups" : "no follow-ups"].join(" · ");
    return kvList([["Persona", `${d.identity.name} — ${d.identity.role}`], ["Expertise", expertise], ["Style", d.behavior.style], ["Traits", d.behavior.traits],
      ["Typical tasks", d.typical_tasks], ["Motivation", d.primary_motivation], ["Decision inputs", d.decision_inputs], ["Questions", questionStyle]]);
  }
  if (kind === "product") {
    return kvList([["Product", `${d.name} (${d.product_id} v${d.product_version})`], ["Problem", d.business_problem],
      ["Data sources", (d.data_sources || []).map((s) => `${s.name}: ${s.description}`)], ["Supported", d.supported],
      ["Not supported", d.not_supported], ["Known limitations", d.known_limitations], ["Typical questions", d.typical_user_questions],
      ["Expected outputs", d.expected_outputs]]);
  }
  if (kind === "reference") {
    const counts = d.kind === "data_catalog"
      ? `${plural(d.tables, "table")}, ${plural(d.relationships, "relationship")}, ${plural(d.rules, "rule")}`
      : plural(d.documents, "document");
    const agent = d.agent_tools == null ? "none (Tool Correctness cannot generate expectations)"
      : `${plural(d.agent_tools, "tool")}, ${plural(d.agent_data_sources, "data source")}, ${plural(d.agent_workflow_stages, "workflow stage")}`;
    return kvList([["Format", human(d.kind)], ["Name", d.name], ["Contents", counts], ["Tool definitions", agent], ["Reference id", d.reference_id], ["Size", `${d.chars.toLocaleString()} characters`]]);
  }
  if (kind === "custom_metrics") {
    return kvList([["Workbook", d.source_name], ["Metrics", d.metrics.map((m) => `${m.provenance}: ${m.text}`)],
      ["Row problems", d.errors.map((e) => `${e.provenance}: ${e.reason}`)]]);
  }
  return kvList([["Instructions", d.name], ["Size", `${d.chars.toLocaleString()} characters`]]);
}

function panel(kind) { return $(`.input[data-kind="${kind}"]`); }
function sample(kind) { return state.samples[kind] || null; }

function currentInput(kind) {
  if (kind === "persona") {
    if (state.personaSource === "sample") return sample("persona") ? { preview: sample("persona"), label: "Default persona", isDefault: true } : null;
  }
  if ((kind === "reference" || kind === "reference_guide") && !state.useReference) return null;
  if (kind === "reference_guide" && state.instructionsSource !== "upload") return null;
  const upload = state.uploads[kind];
  if (upload) return { preview: upload.preview, label: upload.file.name, isDefault: false };
  if ((kind === "product" || kind === "reference") && sample(kind)) {
    return { preview: sample(kind), label: kind === "product" ? "Default product description" : "Default reference", isDefault: true };
  }
  return null;
}

function renderInput(kind) {
  const root = panel(kind);
  const input = currentInput(kind);
  const box = $(`[data-preview-for="${kind}"]`) || $(".preview", root);
  const source = $(".source", root);
  source.className = input ? "source ok" : "source";
  source.replaceChildren(...(input ? [icon("check"), input.label] : []));
  if (input) {
    const children = [previewOf(kind, input.preview.parsed)];
    if (input.preview.raw) children.push(el("details", { class: "raw" }, el("summary", { text: kind === "persona" || kind === "product" ? "View YAML" : "View file" }), el("pre", { text: input.preview.raw })));
    box.replaceChildren(...children);
  } else if (box.dataset.empty) {
    box.replaceChildren(el("div", { class: "preview-empty", text: box.dataset.empty }));
  } else {
    box.replaceChildren();
  }
  const num = $(`[data-num-for="${kind}"]`);
  if (num) num.classList.toggle("ok", Boolean(input));
  if (kind === "product") {
    const status = $("[data-status-for=product]");
    status.className = `pill ${input ? "pill-ok" : "pill-req"}`;
    status.textContent = input ? (input.isDefault ? "Default" : "Uploaded") : "Required";
    $("#product-clear").classList.toggle("hidden", !(state.uploads.product && sample("product")));
    renderComplexityOptions();
  }
  if (kind === "reference") $("#reference-clear").classList.toggle("hidden", !(state.uploads.reference && sample("reference")));
  if (kind === "custom_metrics" && !input && savedWorkbook()) source.replaceChildren(icon("check"), `Saved with the run: ${savedWorkbook()}`);
  if (kind === "persona") renderComplexityOptions();
  renderEvaluation();
  updateUi();
}

async function onFile(kind, file) {
  if (!file) return;
  const root = panel(kind);
  $$(".callout-error", root).forEach((n) => n.remove());
  const form = new FormData();
  form.append("file", file);
  try {
    const preview = await api(`/api/preview/${kind}`, { method: "POST", body: form });
    state.uploads[kind] = { file, preview };
  } catch (err) {
    delete state.uploads[kind];
    root.append(el("div", { class: "callout callout-error" }, icon("warn"), el("div", { text: `${file.name} was not accepted: ${err.message}` })));
  }
  renderInput(kind);
  if (kind === "reference") updateInstructionsPlaceholder();
}

function clearUpload(kind) {
  delete state.uploads[kind];
  $$(".callout-error", panel(kind)).forEach((n) => n.remove());
  renderInput(kind);
  if (kind === "reference") updateInstructionsPlaceholder();
}

function wireDrop(zone, onPick) {
  const input = $("input[type=file]", zone);
  input.addEventListener("change", () => { onPick(input.files[0]); input.value = ""; });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("over"); onPick(e.dataTransfer.files[0]); });
}

function setPersonaSource(source) {
  state.personaSource = source;
  for (const b of $$("#persona-source button")) b.classList.toggle("on", b.dataset.source === source);
  $("[data-drop]", panel("persona")).classList.toggle("hidden", source !== "upload");
  renderInput("persona");
}

function setUseReference(on) {
  state.useReference = on;
  $("#use-reference").checked = on;
  $("#reference-label").textContent = on ? "On · grounded" : "Off · ungrounded";
  $("#reference-on").classList.toggle("hidden", !on);
  $("#reference-off").classList.toggle("hidden", on);
  renderInput("reference");
  renderInput("reference_guide");
}

function setInstructionsSource(source) {
  state.instructionsSource = source;
  for (const b of $$("#instructions-source button")) b.classList.toggle("on", b.dataset.source === source);
  $("#instructions-default").classList.toggle("hidden", source !== "none");
  panel("reference_guide").classList.toggle("hidden", source !== "upload");
  $("#instructions-write").classList.toggle("hidden", source !== "write");
  updateInstructionsPlaceholder();
  renderInput("reference_guide");
}

function updateInstructionsPlaceholder() {
  const defaults = (state.config && state.config.default_instructions) || {};
  const ref = currentInput("reference");
  const kind = ref ? ref.preview.parsed.kind : "data_catalog";
  $("#instructions-text").placeholder = defaults[kind] || "";
}

function renderComplexityOptions() {
  const select = $("#question-complexity");
  const persona = currentInput("persona");
  const prefs = persona ? persona.preview.parsed.question_preferences || {} : {};
  const options = (state.config && state.config.question_complexities) || ["simple", "medium", "complex", "mixed"];
  select.replaceChildren(el("option", { value: "", text: `Persona preference (${prefs.complexity || "mixed"})` }),
    ...options.map((c) => el("option", { value: c, text: c.charAt(0).toUpperCase() + c.slice(1) })));
  select.value = state.questionComplexity;
}

// --- evaluation (run-level metric selection) --------------------------------------------------
function catalog() { return (state.config && state.config.metric_catalog) || []; }
// The run's saved custom-metric workbook (kept by the server unless the user removes it).
function savedWorkbook() {
  const source = state.run && state.run.sources && state.run.sources.custom_metrics;
  return source && source.startsWith("uploaded: ") && !state.removeSavedWorkbook ? fileName(source) : null;
}
function customGiven() { return Boolean($("#custom-metrics-text").value.trim() || state.uploads.custom_metrics || savedWorkbook()); }
function evaluationLocked() { return Boolean(state.run && state.run.evaluation_locked); }
// The selection the run uses: only once locked (a draft is edited in the controls).
function frozenSelection() { return evaluationLocked() ? state.run.metric_selection : null; }

// Fill the Evaluation controls from the run's saved draft / locked selection.
function loadEvaluationDraft() {
  if (!state.run) return;
  const sel = state.run.metric_selection;
  if (sel) {
    state.selectedMetrics = new Set(sel.selected_metrics);
    $("#custom-metrics-text").value = sel.custom_inputs.filter((c) => c.provenance.startsWith("free text item")).map((c) => c.text).join("\n\n");
  }
  $("#scenario-count").value = state.run.scenario_count || (state.config && state.config.scenario_count) || "";
  $("#question-count").value = state.run.question_count || (state.config && state.config.question_count) || "";
  state.questionComplexity = state.run.question_complexity || "";
  state.removeSavedWorkbook = false;
  delete state.uploads.custom_metrics;
  renderComplexityOptions();
  renderInput("custom_metrics");
}

function evaluationForm(lock) {
  const form = new FormData();
  for (const m of catalog().map((x) => x.id).filter((id) => state.selectedMetrics.has(id))) form.append("selected_metrics", m);
  form.append("custom_metrics_text", $("#custom-metrics-text").value);
  if (state.uploads.custom_metrics) form.append("custom_metrics", state.uploads.custom_metrics.file);
  else if (state.removeSavedWorkbook) form.append("remove_custom_metrics", "true");
  if (state.questionComplexity) form.append("question_complexity", state.questionComplexity);
  if ($("#scenario-count").value) form.append("scenario_count", $("#scenario-count").value);
  if ($("#question-count").value) form.append("questions_per_scenario", $("#question-count").value);
  if (lock !== undefined) form.append("lock", lock ? "true" : "false");
  return form;
}

async function lockEvaluation() {
  await withBusy("Locking evaluation", async () => {
    const body = await api(`/api/runs/${encodeURIComponent(state.runId)}/evaluation`, { method: "POST", body: evaluationForm(true) });
    applyRun(body);
    loadEvaluationDraft();
    const sel = state.run.metric_selection;
    log(`Evaluation locked (${plural(sel.selected_metrics.length, "metric")}${sel.custom_inputs.length ? ` + ${sel.custom_inputs.length} custom` : ""})`);
    toast("Evaluation locked");
    showView("connect");
  });
}

async function unlockEvaluation() {
  await withBusy("Unlocking evaluation", async () => {
    const body = await api(`/api/runs/${encodeURIComponent(state.runId)}/evaluation/lock`, { method: "DELETE" });
    applyRun(body);
    loadEvaluationDraft();
    log("Evaluation unlocked for editing");
  });
}
// --- evaluation guidance (judges only; editable at any time, D237) -------------------------
function fillGuidance() {
  const g = state.guidance;
  $("#guidance-text").value = g && g.source === "typed in the UI" ? g.text : "";
  $("#guidance-file").value = "";
}

function renderGuidance() {
  const g = state.guidance;
  $("#guidance-status").textContent = !state.runId
    ? "Start the run first; guidance is saved per run."
    : g ? `Saved: ${g.source} · ${g.text.length} characters · sha256 ${g.sha256.slice(0, 12)}${g.items && g.items.length ? ` · ${g.items.length} item(s): ${g.items.map((i) => `${i.guidance_id} ${human(i.type)}`).join(", ")}` : ""}` : "No guidance saved.";
  const given = $("#guidance-text").value.trim() || $("#guidance-file").files.length;
  $("#save-guidance").disabled = !state.runId || state.busy || !given;
  $("#remove-guidance").classList.toggle("hidden", !g);
  $("#remove-guidance").disabled = state.busy;
  // Re-evaluate: once the product answers are recorded, judge them again with the saved
  // guidance (only the Evaluate step runs; questions and answers are reused).
  const canEvaluate = Boolean(state.runId) && done().has("execute");
  const unsaved = unsavedGuidance();
  $("#reevaluate").classList.toggle("hidden", !canEvaluate);
  $("#reevaluate").disabled = state.busy;
  $("#reevaluate").textContent = unsaved ? "Save and re-evaluate" : "Re-evaluate";
  const note = !canEvaluate ? ""
    : unsaved ? "Unsaved changes: Save and re-evaluate saves them, then judges the recorded answers again."
      : guidanceStale() ? "The current results were judged with different guidance: re-evaluate to apply the saved guidance (questions and product answers are reused)."
        : done().has("evaluate") ? "The current results use the saved guidance." : "Re-evaluate judges the recorded answers with the saved guidance.";
  $("#reevaluate-note").textContent = note;
  $("#reevaluate-note").classList.toggle("hidden", !note);
}

// The run's current evaluations were judged with other guidance than the saved one.
function guidanceStale() {
  if (!done().has("evaluate") || !state.evaluations.length) return false;
  const saved = state.guidance ? state.guidance.sha256 : null;
  return state.evaluations.some((e) => (e.evaluation_guidance_sha256 || null) !== saved);
}

// Typed text or a chosen file that is not the saved guidance yet (an empty box is not a removal).
function unsavedGuidance() {
  const typed = $("#guidance-text").value.trim();
  const g = state.guidance;
  const saved = g && g.source === "typed in the UI" ? g.text.trim() : "";
  return $("#guidance-file").files.length > 0 || (typed !== "" && typed !== saved);
}

async function postGuidance(remove) {
  const form = new FormData();
  const file = $("#guidance-file").files[0];
  if (remove) form.append("remove", "true");
  else if (file) form.append("guidance_file", file);
  else form.append("guidance_text", $("#guidance-text").value);
  const body = await api(`/api/runs/${encodeURIComponent(state.runId)}/evaluation-guidance`, { method: "POST", body: form });
  applyRun(body);
  log(remove ? "Evaluation guidance removed" : `Evaluation guidance saved (${state.guidance.source})`);
}

async function saveGuidance(remove) {
  await withBusy(remove ? "Removing guidance" : "Saving guidance", async () => {
    await postGuidance(remove);
    toast(remove ? "Guidance removed" : done().has("execute") ? "Guidance saved; press Re-evaluate to apply it" : "Guidance saved; the next Evaluate step uses it");
  });
}

// Save pending guidance edits, then re-run only the Evaluate step and open the report.
async function reevaluate() {
  let ok = false;
  await withBusy("Re-evaluating", async () => {
    if (unsavedGuidance()) await postGuidance(false);
    ok = await runStep("evaluate");
  });
  if (ok) { toast("Re-evaluation complete"); showView("report"); }
}

// --- node-level evaluation + RCA (D266) -------------------------------------------------------
function nodeOn() { return Boolean(state.run && state.run.node_evaluation); }
function nodeConnection() { return state.run ? state.run.node_connection || null : null; }
function nodeReady() { return nodeOn() && Boolean(state.nodeCatalogText) && Boolean(nodeConnection()); }

// --- node trace API connection (Product connection page, D267) ---
function setNodeContractFile(file) {
  state.nodeContractFile = file || null;
  $("#node-contract-file").textContent = file ? `Selected: ${file.name}` : "No file: the example contract (Insights NL2SQL agent) is used";
  $("[data-node-contract-drop]").classList.toggle("chosen", Boolean(file));
  renderNodeConnection();
}

function renderNodeConnection() {
  const conn = nodeConnection();
  const wanted = nodeOn() || $("#node-enabled").checked || Boolean(conn);
  $("#node-conn-card").classList.toggle("hidden", !wanted);
  const synced = `${state.runId}|${conn ? conn.base_url || "" : ""}`;
  if (state.nodeConnSynced !== synced) { state.nodeConnSynced = synced; $("#node-api-url").value = conn ? conn.base_url || "" : ""; }
  const pill = $("#node-conn-pill");
  pill.textContent = conn ? "Connected" : "Not connected";
  pill.className = `pill ${conn ? "pill-pass" : "pill-neutral"}`;
  const url = $("#node-api-url").value.trim();
  $("#node-connect").disabled = !state.runId || state.busy || !(url || state.nodeContractFile);
  $("#node-disconnect").disabled = !state.runId || state.busy || !conn;
  $("#node-conn-note").textContent = !state.runId ? "Start the run first."
    : conn ? `Node traces: ${conn.batch_url ? `POST ${conn.batch_url} (${conn.batch_size} sessions per call)` : conn.eval_url}${conn.raw_url ? ` · raw log: ${conn.raw_url}` : " · no raw log (RCA unavailable)"} · contract ${conn.contract_file}`
      : "Enter the node API URL (e.g. http://127.0.0.1:8010), optionally upload its contract, then Connect.";
}

async function connectNodes() {
  await withBusy("Connecting the node API", async () => {
    const form = new FormData();
    form.append("url", $("#node-api-url").value.trim());
    if (state.nodeContractFile) form.append("contract", state.nodeContractFile);
    const body = await api(`/api/runs/${encodeURIComponent(state.runId)}/node-connection`, { method: "POST", body: form });
    state.run = body.state;
    setNodeContractFile(null);
    log(`Node trace API connected: ${state.run.node_connection.batch_url || state.run.node_connection.eval_url}`);
    toast("Node trace API connected");
  });
}

async function disconnectNodes() {
  await withBusy("Disconnecting the node API", async () => {
    const body = await api(`/api/runs/${encodeURIComponent(state.runId)}/node-connection`, { method: "DELETE" });
    state.run = body.state;
    toast("Node trace API disconnected");
  });
}

// Refill the toggle / text only when the SAVED node settings changed (or another run opened):
// any other save on the page (guidance, lock, ...) must not undo an unsaved toggle or wipe text.
function fillNodeSettings() {
  const saved = `${state.runId}|${nodeOn()}|${state.nodeCatalogText || ""}`;
  if (state.nodeSaved === saved) return;
  state.nodeSaved = saved;
  $("#node-enabled").checked = nodeOn();
  $("#node-text").value = state.nodeCatalogText || "";
  $("#node-file").value = "";
}

function renderNodeSettings() {
  const on = $("#node-enabled").checked;
  $("#node-enabled-label").textContent = on ? "On" : "Off";
  $("#node-body").classList.toggle("hidden", !on);
  const given = $("#node-text").value.trim() || $("#node-file").files.length;
  $("#save-nodes").disabled = !state.runId || state.busy || !given;
  const canRun = nodeReady() && done().has("evaluate");
  $("#run-nodes").classList.toggle("hidden", !canRun);
  $("#run-nodes").disabled = state.busy;
  const r = state.nodeReport;
  $("#node-status").textContent = !state.runId ? "Start the run first; node information is saved per run."
    : on && !nodeOn() ? "Not saved yet: upload or paste the node information, then press Save to turn it on."
    : !nodeOn() ? (state.nodeCatalogText ? "Off · node information saved (kept for later)." : "Off.")
      : !nodeConnection() ? "On · now connect the node trace API on the Product connection page (URL + contract)."
      : r ? `On · last node evaluation ${new Date(r.created_at).toLocaleString()} · ${r.questions.length} question(s)`
        : done().has("evaluate") ? "On · press Run node evaluation (Run page card 5 or the report)." : "On · after the Evaluate step, press Run node evaluation (it is not part of Run all).";
}

async function postNodes(enabled) {
  const form = new FormData();
  form.append("enabled", enabled ? "true" : "false");
  const file = $("#node-file").files[0];
  if (enabled && file) form.append("node_file", file);
  else if (enabled) form.append("node_text", $("#node-text").value);
  applyRun(await api(`/api/runs/${encodeURIComponent(state.runId)}/nodes`, { method: "POST", body: form }));
}

async function saveNodes(enabled) {
  await withBusy("Saving node information", async () => {
    await postNodes(enabled);
    log(enabled ? "Node-level evaluation on; node information saved" : "Node-level evaluation off");
    toast(enabled ? "Node information saved" : "Node-level evaluation turned off");
  });
}

function toggleNodes() {
  renderNodeSettings();
  renderNodeConnection();
  // Turning it off is saved at once (the node information is kept); on needs the information.
  if (!$("#node-enabled").checked && nodeOn() && state.runId) saveNodes(false);
}

async function runNodeEvaluation({ stay = false } = {}) {
  await withBusy("Node evaluation", async () => {
    applyRun(await api(`/api/runs/${encodeURIComponent(state.runId)}/node-evaluation`, { method: "POST" }));
    toast("Node evaluation complete");
    if (!stay) showView("report");
  });
}

// Run page cards 5 and 6 (optional): frozen, with the reason, until they can run.
function updateExtraSteps() {
  const evaluated = done().has("evaluate");
  const configured = nodeReady();
  const r = state.nodeReport;
  const traced = r ? r.questions.filter((q) => q.trace_status === "ok").length : 0;
  const rca = state.rca;
  const analysed = rca ? rca.results.filter((x) => x.status === "analysed").length : 0;
  const cards = [
    ["nodes", r, r ? `${traced} of ${plural(r.questions.length, "question")} traced` : ""],
    ["rca", rca, rca ? `${analysed} of ${plural(rca.results.length, "failed question")} analysed` : ""],
  ];
  for (const [key, result, summary] of cards) {
    const node = $(`.step[data-extra="${key}"]`);
    const ready = Boolean(state.runId) && evaluated && configured;
    const btn = $(".step-btn", node);
    btn.disabled = !ready || state.busy;
    btn.textContent = result ? "Re-run" : "Run";
    btn.classList.toggle("btn-primary", ready && !result);
    node.classList.toggle("done", Boolean(result));
    node.classList.toggle("ready", ready && !result);
    const why = !(nodeOn() && state.nodeCatalogText) ? "Turn on Node-level evaluation in the Evaluation tab and save the node information."
      : !nodeConnection() ? "Connect the node trace API on the Product connection page."
      : !evaluated ? "Available after the Evaluate step." : "";
    const status = !(nodeOn() && state.nodeCatalogText) ? ["Off"] : result ? [icon("check"), "Done"] : [ready ? "Ready" : "Pending"];
    $(".step-status", node).replaceChildren(...status);
    $(".step-result", node).textContent = result && !configured ? `${summary} · turn it on again to re-run` : result ? summary : why;
    $(".step-dot", node).textContent = result ? "" : key === "nodes" ? "5" : "6";
    if (result) $(".step-dot", node).append(icon("check"));
  }
}

async function runRca() {
  await withBusy("Root-cause analysis", async () => {
    applyRun(await api(`/api/runs/${encodeURIComponent(state.runId)}/rca`, { method: "POST" }));
    toast(`Root-cause analysis complete (${state.rca ? state.rca.results.length : 0} question(s))`);
  });
}

function scoreText(value) { return value == null ? "—" : pct(value); }

function renderNodes() {
  const r = state.nodeReport;
  $("#nodes-block").classList.toggle("hidden", !(state.kpis && (r || nodeOn())));
  $("#report-run-nodes").classList.toggle("hidden", !(nodeReady() && done().has("evaluate")));
  $("#report-run-nodes").disabled = state.busy;
  $("#report-run-nodes").textContent = r ? "Re-run node evaluation" : "Run node evaluation";
  if (!r) {
    $("#nodes-sub").replaceChildren(el("span", { text: !nodeOn() ? "" : !nodeConnection() ? "Connect the node trace API on the Product connection page, then run node evaluation." : "Not run yet." }));
    $("#node-starts").replaceChildren();
    $("#nodes-table thead").replaceChildren(); $("#nodes-table tbody").replaceChildren();
    $("#node-reqs").replaceChildren();
    return;
  }
  const traced = r.questions.filter((q) => q.trace_status === "ok");
  const untraced = r.questions.filter((q) => q.trace_status !== "ok");
  const missing = untraced.length;
  // Questions without a node trace (API error, trace status "error", ...): listed with why, never
  // judged and left out of every figure, so a trace problem never lowers a pass rate (D277).
  let noTrace = null;
  if (missing) {
    noTrace = el("button", { class: "chip issues-warn", type: "button", title: untraced.map((q) => `${q.question_id}: ${q.trace_note || "no trace"}`).join("\n"), text: `${missing} without a node trace · not judged; every figure uses the ${traced.length} traced (hover for why, click to list)` });
    noTrace.addEventListener("click", () => filterToQuestions(untraced.map((q) => q.question_id), "questions without a node trace"));
  }
  const agreement = Object.entries(r.verdict_agreement || {}).map(([node, c]) => {
    const name = (r.nodes.find((n) => n.node === node) || { name: node }).name;
    return `${name} vs answer evaluation: agrees ${(c.agree_pass || 0) + (c.agree_fail || 0)} · false pass ${c.false_pass || 0} · false fail ${c.false_fail || 0}${c.out_of_scope_fail ? ` · answer failed outside its scope ${c.out_of_scope_fail}` : ""}`;
  });
  $("#nodes-sub").replaceChildren(...[
    el("b", { text: `${traced.length} of ${plural(r.questions.length, "question")} traced` }),
    el("span", { text: `evaluated ${when(r.created_at)}` }),
    r.node_information_hash ? el("span", { class: "muted", title: "Fingerprint of the node instructions this evaluation used (also in run.log). If it changes after you edit the file, the new version was used.", text: `node instructions ${r.node_information_hash}` }) : null,
    noTrace,
    ...agreement.map((t) => el("span", { text: t })),
    r.judge_model ? el("span", { class: "muted", title: "The model that judged the nodes and the version of the Node Judge prompt (also in run.log)", text: `judge ${r.judge_model} · prompt ${r.judge_prompt_hash || "-"}` }) : null,
    ...(r.config_warnings || []).map((w) => el("span", { class: "issues-warn", text: `Warning: ${w}` })),
    Object.keys(r.unmatched_nodes || {}).length ? el("span", {
      class: "muted",
      title: "Node names found in the traces that match no node id or alias in the node instructions (shown as context to the Node Judge, not scored). If a node you expect to be scored is listed here, add this exact name to its aliases.",
      text: `Not evaluated (in traces): ${Object.entries(r.unmatched_nodes).map(([n, c]) => `${n} (${c})`).join(" · ")}`,
    }) : null,
  ].filter(Boolean));
  // Root causes: per failed answer, the earliest node that scored 0 on its own (D271).
  const roots = r.nodes.filter((n) => n.root_causes > 0).sort((a, b) => b.root_causes - a.root_causes);
  const unattributed = traced.filter((q) => q.answer_failed && !q.root_cause_node);
  const flagged = traced.filter((q) => (q.review_flags || []).length);
  const chips = [...roots.map((n) => {
    const ids = traced.filter((q) => q.root_cause_node === n.node).map((q) => q.question_id);
    const chip = el("button", { class: "chip", type: "button", title: `${n.root_causes} failed answer(s) start at ${n.name}: show them`, text: `${n.name} · ${n.root_causes}` });
    chip.addEventListener("click", () => filterToQuestions(ids, `root cause ${n.name}`));
    return chip;
  })];
  if (unattributed.length) {
    const chip = el("button", { class: "chip", type: "button", title: unattributed.map((q) => `${q.question_id}: ${q.attribution_note}`).join("\n"), text: `Unattributed · ${unattributed.length}` });
    chip.addEventListener("click", () => filterToQuestions(unattributed.map((q) => q.question_id), "failed answers with no root-cause node"));
    chips.push(chip);
  }
  // Node / answer conflicts and date-source problems to review, one chip per category (D278);
  // a report written before D278 has only the text flags: one "Needs review" chip.
  const review = [];
  const byCategory = {};
  for (const q of traced) for (const f of q.review_findings || []) (byCategory[f.category] ||= []).push([q.question_id, f]);
  for (const [category, items] of Object.entries(byCategory)) {
    const [label, hint] = REVIEW_LABELS[category] || [category, ""];
    const ids = [...new Set(items.map(([id]) => id))];
    const chip = el("button", { class: "chip issues-warn", type: "button", title: `${hint}\n\n${items.map(([id, f]) => `${id} · ${f.node} (${f.basis === "code" ? "exact facts" : "Node Judge decisions"}): ${f.explanation}`).join("\n")}`, text: `${label} · ${ids.length}` });
    chip.addEventListener("click", () => filterToQuestions(ids, label.toLowerCase()));
    review.push(chip);
  }
  const legacy = flagged.filter((q) => !(q.review_findings || []).length);
  if (legacy.length) {
    const chip = el("button", { class: "chip issues-warn", type: "button", title: legacy.map((q) => `${q.question_id}: ${q.review_flags.join("; ")}`).join("\n"), text: `Needs review · ${legacy.length}` });
    chip.addEventListener("click", () => filterToQuestions(legacy.map((q) => q.question_id), "node / answer conflicts to review"));
    review.push(chip);
  }
  $("#node-starts").replaceChildren(
    ...(chips.length ? [el("span", { text: "Root cause of failed answers:" }), ...chips] : []),
    ...(review.length ? [el("span", { text: "To review:" }), ...review] : []),
  );
  // Most failed requirement of a node (own failures): its id, count and text (D274).
  const topReason = (node) => {
    const counts = {}; const texts = {};
    for (const q of traced) for (const x of q.runs) {
      if (x.node !== node) continue;
      for (const c of x.checks) {
        if (c.outcome !== "failed" || c.inherited_from) continue;
        const key = c.source === "llm" ? c.check.split(":")[0] : c.check;
        counts[key] = (counts[key] || 0) + 1;
        texts[key] = texts[key] || c.requirement || c.detail;
      }
    }
    const best = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    return best ? { text: `${best[0]} failed ×${best[1]}`, title: texts[best[0]] } : null;
  };
  const head = [["Node", "", ""], ["Pass rate", "", "Runs scoring 1 / runs scored"], ["Scored", "num", "Node runs scored"], ["Failed", "num", "Runs below 1 that failed on their own"],
    ["Inherited", "num", "Runs below 1 only because their input was already wrong"], ["Undecided", "num", "Runs the Node Judge could not decide"],
    ["Not run", "num", "Questions where the node did not run"], ["Root cause", "num", "Failed answers whose earliest own score-0 node is this one"]];
  $("#nodes-table thead").replaceChildren(el("tr", {}, head.map(([h, c, t]) => el("th", { class: c || null, title: t || null, text: h }))));
  const maxRoot = Math.max(0, ...r.nodes.map((n) => n.root_causes || 0));
  $("#nodes-table tbody").replaceChildren(...r.nodes.map((n) => {
    const failing = traced.filter((q) => q.runs.some((x) => x.node === n.node && x.score != null && x.score < 1 && !x.inherited)).map((q) => q.question_id);
    const name = failing.length ? el("button", { class: "link-btn", type: "button", title: "Show the questions where this node failed", text: n.name }) : el("span", { text: n.name });
    if (failing.length) name.addEventListener("click", () => filterToQuestions(failing, `${n.name} failed`));
    const rate = n.pass_rate == null ? el("span", { class: "muted", text: "—" })
      : el("div", { class: "node-rate" }, el("div", { class: `meter ${n.pass_rate >= 1 ? "good" : n.pass_rate <= 0 ? "bad" : ""}` }, el("div", { style: `width:${Math.max(n.pass_rate * 100, n.pass_rate > 0 ? 2 : 0)}%` })), el("b", { text: pct(n.pass_rate) }));
    const reason = topReason(n.node);
    return el("tr", { class: n.root_causes && n.root_causes === maxRoot ? "first-fail" : null },
      el("td", {}, name, el("div", { class: "issue-bug-meta", text: n.node }),
        reason ? el("div", { class: "node-reason clamp", title: reason.title, text: `Most failed: ${reason.text}` }) : null),
      el("td", {}, rate),
      el("td", { class: "num", text: String(n.runs_scored) }), el("td", { class: "num", text: String(n.failed_own) }),
      el("td", { class: "num", text: String(n.inherited) }), el("td", { class: "num", text: String(n.inconclusive) }),
      el("td", { class: "num", text: String(n.questions_not_run) }), el("td", { class: "num", text: String(n.root_causes || 0) }));
  }));
  renderRequirementStats(r);
}

// Per requirement of every node (D274): how often it passed, failed, was unresolved or did not
// apply, over all runs (a grounded requirement over all its question items).
function renderRequirementStats(r) {
  const rows = r.nodes.flatMap((n) => (n.requirements || []).map((q) => ({ node: n.name, ...q })));
  if (!rows.length) { $("#node-reqs").replaceChildren(); return; }
  const head = ["Node", "Requirement", "Severity", "Passed", "Failed", "Unresolved", "Not applicable", "Check"];
  const table = el("table", { class: "table" },
    el("thead", {}, el("tr", {}, head.map((h, i) => el("th", { class: i >= 3 && i <= 6 ? "num" : null, text: h })))),
    el("tbody", {}, rows.map((q) => el("tr", { class: q.failed ? "first-fail" : null },
      el("td", { class: "nowrap", text: q.node }), el("td", { class: "nowrap", text: q.requirement }),
      el("td", { text: q.severity }), el("td", { class: "num", text: String(q.passed) }),
      el("td", { class: "num", text: String(q.failed) }), el("td", { class: "num", text: String(q.unresolved) }),
      el("td", { class: "num", text: String(q.not_applicable) }),
      el("td", { class: "wide" }, el("div", { class: "clamp", title: q.check, text: q.check }))))));
  $("#node-reqs").replaceChildren(el("details", { class: "raw" },
    el("summary", { text: `Requirement results (${rows.length} requirements, decided per run)` }),
    el("div", { class: "table-wrap flat" }, table)));
}

function renderRca() {
  const report = state.rca;
  const canRun = nodeReady() && done().has("evaluate");
  $("#rca-block").classList.toggle("hidden", !(state.kpis && (report || nodeOn())));
  const button = $("#run-rca");
  button.textContent = report ? "Run RCA again" : "Run RCA on failed questions";
  button.disabled = state.busy || !canRun;
  button.title = canRun ? "" : !nodeConnection() ? "Connect the node trace API on the Product connection page first" : "Available after the Evaluate step";
  if (!report) {
    $("#rca-sub").replaceChildren(el("span", { text: canRun ? "Analyses each failed, unanswered or errored question from its raw session log." : button.title }));
    $("#rca").replaceChildren();
    return;
  }
  const analysed = report.results.filter((x) => x.status === "analysed");
  const byNode = {};
  for (const x of analysed) byNode[x.root_cause_node] = (byNode[x.root_cause_node] || 0) + 1;
  const top = Object.entries(byNode).sort((a, b) => b[1] - a[1]).map(([n, c]) => `${n} ${c}`).join(" · ");
  const failedCount = report.results.length - analysed.length;
  $("#rca-sub").replaceChildren(...[el("b", { text: `${analysed.length} of ${plural(report.results.length, "failed question")} analysed` }),
    el("span", { text: `run ${when(report.created_at)}` }),
    top ? el("span", { text: `Root cause by node: ${top}` }) : null,
    failedCount ? el("span", { class: "issues-warn", text: `${failedCount} could not be analysed` }) : null].filter(Boolean));
  if (!report.results.length) { $("#rca").replaceChildren(el("div", { class: "empty-card", text: "No failed questions to analyse." })); return; }
  $("#rca").replaceChildren(...report.results.map(rcaCard));
}

function rcaCard(x) {
  const row = state.rows.find((r) => r.question_id === x.question_id);
  const open = el("button", { class: "link-btn", type: "button", text: `Open ${x.question_id}` });
  if (row) open.addEventListener("click", () => openDrawer(row));
  if (x.status !== "analysed") {
    return el("div", { class: "issue sev-low" }, el("div", { class: "issue-head" }, el("span", { class: "issue-id", text: x.question_id }), pill("not analysed", "neutral")),
      el("div", { class: "issue-action", text: x.note || "" }), open);
  }
  const sev = x.owner === "product" ? "high" : "medium";
  return el("div", { class: `issue sev-${sev}` },
    el("div", { class: "issue-head" }, el("span", { class: "issue-id", text: `${x.question_id} · ${human(x.failure_type)}` }),
      el("span", { class: "issue-pills" }, pill(`root: ${x.root_cause_node}`, "blue"), pill(human(x.owner), x.owner === "evaluator" ? "neutral" : "fail"), pill(`${x.confidence} confidence`, "neutral"))),
    el("div", { class: "issue-title", text: x.root_cause }),
    el("ol", { class: "issue-examples" }, x.causal_chain.map((step) => el("li", {}, el("b", { text: `${step.node}${step.run ? `#${step.run}` : ""}: ` }), `${step.what_happened} `, el("q", { text: step.evidence })))),
    el("div", { class: "issue-action" }, el("b", { text: "Fix: " }), x.recommended_fix),
    x.log_cut ? el("div", { class: "issue-foot issues-warn", text: x.note || "The session log was cut to fit." }) : null,
    open);
}

function nodeSections(questionId) {
  const out = [];
  const q = state.nodeReport && state.nodeReport.questions.find((x) => x.question_id === questionId);
  if (q) {
    const answer = q.answer_failed === true ? "failed" : q.answer_failed === false ? "passed" : "not decided";
    const body = q.trace_status !== "ok" ? [callout("warn", "No node trace: not judged.", q.trace_note || "")]
      : [kvList([["Answer", answer], ["Root cause node", q.root_cause_node || q.attribution_note || "—"],
        ["Minor node defects", (q.minor_defects || []).join(", ") || "—"],
        ...((q.review_findings || []).length
          ? [["Needs review", q.review_findings.map((f) => `${(REVIEW_LABELS[f.category] || [f.category])[0]} · ${f.node}: ${f.explanation}`).join("\n")]]
          : (q.review_flags || []).length ? [["Needs review", q.review_flags.join("; ")]] : []),
        ["Did not run", q.not_run.join(", ") || "—"], ...(q.judge_note ? [["Node Judge", q.judge_note]] : [])]),
        ...q.runs.map(nodeRunDetails)];
    out.push(section("Node evaluation", ...body));
  }
  const rca = state.rca && state.rca.results.find((x) => x.question_id === questionId);
  if (rca) out.push(section("Root-cause analysis", rcaCard(rca)));
  return out;
}

// One node run in the question drawer: code's score explanation, coverage, then every check
// (code checks and the requirement decisions) with its evidence (D274).
function nodeRunDetails(r) {
  const cov = r.coverage;
  const coverage = cov ? `${cov.passed} passed · ${cov.failed} failed · ${cov.unresolved} unresolved · ${cov.not_applicable} not applicable of ${cov.assigned} requirements` : "";
  const tone = { passed: "pass", failed: "fail", unresolved: "warn", not_applicable: "neutral" };
  const checks = r.checks.map((c) => el("div", { class: `node-check ${c.outcome}` },
    el("div", { class: "node-check-head" },
      el("b", { text: c.check }),
      pill(c.outcome + (c.severity ? ` · ${c.severity}` : ""), tone[c.outcome] || "neutral"),
      c.source === "code" ? el("small", { class: "muted", text: "code check" }) : null),
    c.requirement ? el("div", { class: "node-check-req", text: c.requirement }) : null,
    el("div", { class: "node-check-why", text: c.detail }),
    c.inherited_from ? el("small", { class: "muted", text: `Inherited from ${c.inherited_from}` }) : null,
    c.evidence ? el("pre", { class: "evidence", text: c.evidence }) : null));
  return el("details", { class: "raw" },
    el("summary", { text: `${r.run_id ? `${r.run_id} · ` : ""}${r.node}#${r.run} · ${r.score == null ? human(r.status) : `score ${r.score}`}${r.inherited ? " (inherited)" : ""}` }),
    el("p", { class: "node-run-reason", text: r.reason }),
    coverage ? el("p", { class: "muted", text: coverage }) : null,
    (r.observations || []).length ? el("p", { class: "muted", text: `Observations (not scored): ${r.observations.join("; ")}` }) : null,
    el("div", { class: "node-checks" }, checks));
}

// Metrics whose evidence is retrieved context: the connection page then asks for its source.
function needsContext() {
  if (state.metricConfig) return state.metricConfig.definitions.some((d) => (d.required_execution_evidence || []).some((k) => ["retrieved_context", "ranked_context", "citations", "grounding_evidence"].includes(k)));
  const ids = frozenSelection() ? frozenSelection().selected_metrics : [...state.selectedMetrics];
  return catalog().some((m) => m.needs_context && ids.includes(m.id));
}

function renderEvaluation() {
  if (!state.config) return;
  renderGuidance();
  renderNodeSettings();
  const frozen = frozenSelection();
  const chosen = new Set(frozen ? frozen.selected_metrics : [...state.selectedMetrics]);
  const labels = state.config.metric_categories || {};
  const groups = {};
  for (const m of catalog()) (groups[m.category] = groups[m.category] || []).push(m);
  $("#metric-groups").replaceChildren(...Object.entries(groups).map(([category, metrics]) => el("div", { class: "metric-group" },
    el("h3", { text: labels[category] || human(category) }),
    el("div", { class: "param-grid" }, metrics.map((m) => {
      const box = el("input", { type: "checkbox", disabled: frozen || state.busy ? "" : null });
      box.checked = chosen.has(m.id);
      box.addEventListener("change", () => { if (box.checked) state.selectedMetrics.add(m.id); else state.selectedMetrics.delete(m.id); renderEvaluation(); updateUi(); });
      const notes = [m.needs_context ? "needs retrieved context" : "", m.needs_expectations ? "question-specific expectation" : "", m.counts_toward_verdict ? "" : "reported, not in the verdict"].filter(Boolean).join(" · ");
      return el("label", { class: `param${box.checked ? " active" : ""}` },
        el("div", { class: "param-name" }, box, " ", m.display_name), el("div", { class: "param-help", text: m.description }),
        notes ? el("div", { class: "param-inputs", text: notes }) : null);
    })))));
  const count = chosen.size + (frozen ? frozen.custom_inputs.length : 0);
  const pillNode = $("#metrics-pill");
  pillNode.className = `pill ${count || customGiven() ? "pill-ok" : "pill-req"}`;
  pillNode.textContent = frozen ? `${plural(count, "metric")} (frozen)` : `${plural(chosen.size, "built-in metric")}${customGiven() ? " + custom" : ""}`;
  for (const id of ["custom-metrics-text", "scenario-count", "question-count", "question-complexity"]) $(`#${id}`).disabled = Boolean(frozen) || state.busy;
  for (const zone of $$("[data-drop]", panel("custom_metrics"))) zone.classList.toggle("hidden", Boolean(frozen));
  $("#custom-clear").classList.toggle("hidden", Boolean(frozen) || !(state.uploads.custom_metrics || savedWorkbook()));
  const scenariosDone = done().has("scenarios");
  $("#lock-evaluation").classList.toggle("hidden", Boolean(frozen));
  $("#lock-evaluation").disabled = !state.runId || state.busy || !(state.selectedMetrics.size > 0 || customGiven());
  $("#unlock-evaluation").classList.toggle("hidden", !frozen || scenariosDone || !state.run.metric_selection);
  $("#unlock-evaluation").disabled = state.busy;
  $("#lock-hint").textContent = !state.runId ? "Start the run in Test setup first; your choices here are kept as its draft."
    : frozen ? (scenariosDone ? "Locked: scenarios were generated with this evaluation." : "Locked. Edit it again any time before the scenarios are generated.")
      : state.selectedMetrics.size > 0 || customGiven() ? "Lock the evaluation to continue to the product connection."
        : "Select at least one metric (or add a custom metric).";
  let node;
  if (frozen) {
    const unavailable = state.metricConfig ? state.metricConfig.definitions.filter((d) => d.availability === "unavailable") : [];
    node = callout("info", `Run ${state.run.run_id} uses this selection.`,
      el("div", {}, scenariosDone ? "The metric selection is part of the run and frozen in its metric configuration (start a new run to change it). The evaluation guidance below can still be changed: Re-evaluate applies it to the recorded answers." : "The evaluation is locked. Use Edit evaluation to change it before the scenarios are generated.",
        frozen.custom_inputs.length ? list(frozen.custom_inputs.map((c) => `${c.provenance}: ${c.text}`)) : null,
        unavailable.length ? el("div", { class: "hint-warn", text: `Not compiled: ${unavailable.map((d) => `${d.metric_id} (${d.unavailable_reason})`).join("; ")}` }) : null));
  } else if (state.run && state.run.legacy_evaluation_profile) {
    node = callout("warn", "Legacy run.", `This run was created with the ${state.run.legacy_evaluation_profile.toUpperCase()} evaluation profile; its results stay readable. Start a new run to use metric selection.`);
  } else if (state.run) {
    node = callout("warn", `Run ${state.run.run_id}: evaluation draft.`, "Review the metrics, custom metrics and generation settings, then lock the evaluation. Scenarios can be generated only after it is locked.");
  } else {
    node = callout("info", "Applies to the whole run.", "Each selected metric gets one result per question: a score, or a status with its reason (not applicable, cannot generate, evidence unavailable, inconclusive, evaluation error). Retrieval metrics need a context source in Product connection.");
  }
  $("#evaluation-callout").replaceChildren(node);
}

// --- readiness / run creation -----------------------------------------------------------------
function readiness() {
  const persona = Boolean(currentInput("persona"));
  const product = Boolean(currentInput("product"));
  const reference = currentInput("reference");
  const problems = [];
  if (state.useReference && !reference) problems.push("Upload reference data or switch it off.");
  const metrics = state.selectedMetrics.size > 0 || customGiven();
  if (!metrics) problems.push("Select at least one metric (or add a custom metric) in the Evaluation tab.");
  const referenceOk = !state.useReference || Boolean(reference);
  return { persona, product, reference: referenceOk, metrics, problems, ok: persona && product && referenceOk && metrics };
}

function updateReadiness() {
  const r = readiness();
  $("#chk-persona").className = r.persona ? "ok" : "";
  $("#chk-product").className = r.product ? "ok" : "";
  $("#chk-reference").className = r.reference ? "ok" : "";
  $("#chk-metrics").className = r.metrics ? "ok" : "";
  $("#chk-reference").textContent = state.useReference ? "Reference data" : "Reference data (off · ungrounded)";
  $("#chk-metrics").textContent = `Evaluation metrics · ${state.selectedMetrics.size}${customGiven() ? " + custom" : ""}`;
  $("#start-hint").textContent = r.problems.length ? r.problems[0]
    : r.ok ? (state.runId ? "Starting again creates a new run." : "Ready to start.")
      : "Complete the required inputs to start.";
  $("#start-hint").classList.toggle("hint-warn", r.problems.length > 0);
  $("#create-run").disabled = !r.ok || state.busy;
}

async function createRun() {
  const form = new FormData();
  if (state.personaSource === "upload" && state.uploads.persona) form.append("persona", state.uploads.persona.file);
  if (state.uploads.product) form.append("product", state.uploads.product.file);
  if (state.useReference) {
    if (state.uploads.reference) form.append("reference", state.uploads.reference.file);
    if (state.instructionsSource === "upload" && state.uploads.reference_guide) form.append("reference_guide", state.uploads.reference_guide.file);
    if (state.instructionsSource === "write") form.append("reference_instructions", $("#instructions-text").value);
  }
  form.append("use_reference", state.useReference ? "true" : "false");
  form.append("persona_queries", $("#persona-queries").value);
  if (state.questionComplexity) form.append("question_complexity", state.questionComplexity);
  for (const m of catalog().map((x) => x.id).filter((id) => state.selectedMetrics.has(id))) form.append("selected_metrics", m);
  form.append("custom_metrics_text", $("#custom-metrics-text").value);
  if (state.uploads.custom_metrics) form.append("custom_metrics", state.uploads.custom_metrics.file);
  if ($("#scenario-count").value) form.append("scenario_count", $("#scenario-count").value);
  if ($("#question-count").value) form.append("questions_per_scenario", $("#question-count").value);
  await withBusy("Starting run", async () => {
    const body = await api("/api/runs", { method: "POST", body: form });
    state.runId = body.state.run_id;
    history.replaceState(null, "", `${location.pathname}?run=${encodeURIComponent(state.runId)}#evaluation`);
    for (const node of $$(".step")) { node.classList.remove("done", "error", "running"); $(".step-result", node).textContent = ""; }
    applyRun(body);
    log(`Run ${state.runId} started (${plural(state.run.metric_selection.selected_metrics.length, "metric")}${state.run.metric_selection.custom_inputs.length ? ` + ${state.run.metric_selection.custom_inputs.length} custom` : ""}, ${state.useReference ? "grounded" : "ungrounded"})`);
    loadEvaluationDraft();
    toast(`Run ${state.runId} started: review and lock the evaluation`);
    showView("evaluation");
    loadRecent();
  });
}

// --- product connection -----------------------------------------------------------------------
function setContractSource(source) {
  state.contractSource = source;
  for (const b of $$("#contract-source button")) b.classList.toggle("on", b.dataset.source === source);
  $("#contract-upload").classList.toggle("hidden", source !== "upload");
  $("#contract-mock").classList.toggle("hidden", source !== "mock");
  updateUi();
}

function setContractFile(file) {
  state.contractFile = file || null;
  $("#contract-file").textContent = file ? `Selected: ${file.name}` : "Request body template and response mapping";
  $("[data-contract-drop]").classList.toggle("chosen", Boolean(file));
  updateUi();
}

function setContextSource(source) {
  state.contextSource = source;
  for (const b of $$("#context-source button")) b.classList.toggle("on", b.dataset.source === source);
  const help = {
    response_field: "The contract maps the retrieved chunks (and citations) in the product response: response_mapping.context / citations.",
    context_api: "The contract has a context_api section: the context of the SAME execution is fetched after the answer, correlated by request / session / trace id.",
    none: "No retrieved context: retrieval and grounding metrics are reported as evidence unavailable.",
  };
  $("#context-help").textContent = help[source];
}

function canConnect() {
  if (!state.runId || state.busy) return false;
  const url = $("#product-url").value.trim();
  return state.contractSource === "mock" ? Boolean(url) : Boolean(url && state.contractFile);
}

async function connect() {
  const url = $("#product-url").value.trim();
  await withBusy("Connecting", async () => {
    if (state.contractSource === "mock") {
      const body = await postJson(`/api/runs/${state.runId}/contract`, { url });
      state.run = body.state;
      log(`Mock product contract for ${url}`);
      toast("Mock product ready");
    } else {
      const form = new FormData();
      form.append("url", url);
      form.append("contract", state.contractFile);
      if (needsContext()) form.append("context_source", state.contextSource);
      const body = await api(`/api/runs/${state.runId}/connection`, { method: "POST", body: form });
      state.run = body.state;
      state.productLogin = null; // a new contract needs its own login
      log(`Connected to ${state.run.connection.product_url} (${state.contractFile.name})`);
      toast("Product connected");
    }
    renderConnection();
  });
}

async function disconnect() {
  await withBusy("Disconnecting", async () => {
    const body = await api(`/api/runs/${state.runId}/connection`, { method: "DELETE" });
    state.run = body.state;
    state.productLogin = null;
    renderConnection();
    log("Product disconnected - the configured adapter answers");
  });
}

function renderConnection() {
  const box = $("#contract");
  box.replaceChildren();
  const status = $("#conn-pill");
  const run = state.run || {};
  const fact = (k, v) => el("div", { class: "fact" }, el("b", { text: k }), el("span", { text: v }));
  const source = run.connection ? "upload" : run.contract ? "mock" : null;
  if (source && source !== state.contractSource) {
    state.contractSource = source;
    for (const b of $$("#contract-source button")) b.classList.toggle("on", b.dataset.source === source);
    $("#contract-upload").classList.toggle("hidden", source !== "upload");
    $("#contract-mock").classList.toggle("hidden", source !== "mock");
  }
  if (run.connection) {
    const c = run.connection;
    status.className = "pill pill-ok"; status.replaceChildren(icon("check"), "Connected");
    if (!$("#product-url").value) $("#product-url").value = c.product_url;
    const mapping = c.response_mapping;
    const outcomes = ["answered", mapping.clarification_when && "clarification", mapping.denied_when && "denied", "error"].filter(Boolean);
    const adapter = c.adapter_type === "http_sse" ? "streaming (SSE) · " : "";
    box.append(
      el("div", { class: "facts" },
        fact("Endpoint", `${adapter}${c.method} ${c.product_url}`), fact("Contract", c.contract_file),
        fact("Headers", c.header_names.length ? `${c.header_names.join(", ")} (values hidden)` : "none"),
        fact("Recognised outcomes", outcomes.join(", ")),
        fact("Retrieved context", c.context_source === "context_api" ? `context API ${c.context_api_url}` : c.context_source === "response_field" ? "in the product response" : "not available")),
      el("details", { class: "raw" }, el("summary", { text: "View request template and response mapping" }),
        el("pre", { text: JSON.stringify({ timeout: c.timeout, request_template: c.request_template, response_mapping: mapping, stream: c.stream || undefined }, null, 2) })),
      c.auth_url ? loginBlock(c) : null,
    );
    return;
  }
  if (run.contract) {
    const contract = run.contract;
    status.className = "pill pill-warn"; status.textContent = "Mock product";
    if (!$("#product-url").value) $("#product-url").value = contract.product_url;
    box.append(
      el("div", { class: "facts" },
        fact("Product", contract.product_id), fact("Endpoint", `${contract.ask.method} ${contract.ask.path}`),
        fact("Outcomes", contract.outcomes.join(", ")), fact("Contract", `${contract.contract_version} (mock)`)),
      el("details", { class: "raw" }, el("summary", { text: "View contract JSON" }), el("pre", { text: JSON.stringify(contract, null, 2) })),
      callout("warn", "Demo mode.", "No real call is made: answers come from an AI stand-in for the described product, not from the product itself."),
    );
    return;
  }
  status.className = "pill pill-neutral"; status.textContent = "Not connected";
}

// Product login (D263): the contract's auth section signs in for the product calls and renews
// the token during the run. The user ID and password stay in the server's memory only.
function loginBlock(c) {
  const login = state.productLogin;
  const field = (id, label, attrs) => el("div", {}, el("label", { class: "label", for: id, text: label }), el("input", { id, autocomplete: "off", ...attrs }));
  const until = login && login.valid_until ? ` · token valid until ${when(login.valid_until)}` : "";
  const actions = el("div", { class: "form-actions" },
    el("button", { id: "login-btn", class: "btn btn-primary", type: "button", text: login ? "Log in again" : "Log in" }),
    login ? el("button", { id: "logout-btn", class: "btn", type: "button", text: "Log out" }) : null,
    el("span", { class: "hint", text: login ? `Logged in as ${login.user}${until}.` : "Not logged in." }));
  const node = el("div", { class: "sub-input" },
    el("span", { class: "label", text: "Product login" }),
    el("p", { class: "help", text: "The contract signs in to get the product token and renews it during the run (before it expires, or after a rejected call). Kept in the server's memory only: log in again after a server restart." }),
    el("div", { class: "conn-grid" },
      field("login-url", "Login URL", { type: "url", value: (login && login.url) || c.auth_url }),
      field("login-user", "User ID", { type: "text", value: (login && login.user) || "" })),
    field("login-password", "Password", { type: "password", autocomplete: "new-password" }),
    actions);
  $("#login-btn", node).addEventListener("click", productLogin);
  if (login) $("#logout-btn", node).addEventListener("click", productLogout);
  return node;
}

async function productLogin() {
  const data = { url: $("#login-url").value.trim(), user: $("#login-user").value.trim(), password: $("#login-password").value };
  if (!data.user || !data.password) { toast("Enter the user ID and password", "error"); return; }
  await withBusy("Product login", async () => {
    const body = await postJson(`/api/runs/${state.runId}/product-login`, data);
    state.productLogin = body.product_login;
    log(`Product login as ${data.user} succeeded`);
    toast("Logged in");
    renderConnection();
  });
}

async function productLogout() {
  await withBusy("Product logout", async () => {
    await api(`/api/runs/${state.runId}/product-login`, { method: "DELETE" });
    state.productLogin = null;
    renderConnection();
  });
}

// --- pipeline ---------------------------------------------------------------------------------
function done() { return new Set(state.run ? state.run.steps_done : []); }
function adapterName() { return state.config ? state.config.product_adapter : "configured"; }

function updateUi() {
  const d = done();
  STEPS.forEach((step, i) => {
    const node = $(`.step[data-step="${step}"]`);
    const ready = Boolean(state.runId) && (i === 0 ? evaluationLocked() : d.has(STEPS[i - 1]));
    const btn = $(".step-btn", node);
    // Evaluate done with other guidance than the saved one: out of date, re-run to apply it.
    const stale = step === "evaluate" && guidanceStale();
    btn.disabled = !ready || state.busy;
    btn.textContent = stale ? "Re-evaluate" : d.has(step) ? "Re-run" : "Run";
    btn.classList.toggle("btn-primary", ready && (!d.has(step) || stale));
    if (!node.classList.contains("running") && !node.classList.contains("error")) {
      node.classList.toggle("done", d.has(step) && !stale);
      node.classList.toggle("ready", ready && (!d.has(step) || stale));
      const status = $(".step-status", node);
      status.replaceChildren(...(stale ? [icon("warn"), "Guidance changed"] : d.has(step) ? [icon("check"), "Done"] : [ready ? "Ready" : "Pending"]));
      $(".step-dot", node).textContent = d.has(step) ? "" : String(i + 1);
      if (d.has(step)) $(".step-dot", node).append(icon("check"));
    }
  });
  const completed = STEPS.filter((s) => d.has(s)).length;
  $("#progress-bar").style.width = `${(completed / STEPS.length) * 100}%`;
  $("#progress-label").textContent = `${completed} of ${STEPS.length} steps`;
  $("#run-all").disabled = !state.runId || state.busy || completed === STEPS.length || !evaluationLocked();
  updateExtraSteps();
  renderNodeConnection();
  $("#connect").disabled = !canConnect();
  $("#disconnect").disabled = !state.runId || state.busy || !(state.run && (state.run.connection || state.run.contract));
  updateReadiness();

  const connection = state.run && state.run.connection;
  const mock = state.run && state.run.contract;
  const adapter = adapterName();
  $("#execute-desc").textContent = connection
    ? `Each question is sent to ${connection.product_url}; answers are recorded, never executed.`
    : mock ? "Each question goes to the mock product (AI stand-in); answers are recorded."
      : `Each question goes to the configured "${adapter}" adapter; answers are recorded.`;
  $("#adapter-note").textContent = connection || mock ? "" : state.runId
    ? `Not connected: questions would go to the configured "${adapter}" adapter.`
    : "Start a run in Test setup first.";
  const grounded = state.run ? state.run.sources.reference !== "off" : state.useReference;
  $("#scenarios-desc").textContent = grounded
    ? "Creates business scenarios from Persona, Product and the operational capabilities in Reference data."
    : "Business goals this persona would pursue with the product.";
  const defaults = state.config || {};
  const scenarios = (state.run && state.run.scenario_count) || defaults.scenario_count;
  const perScenario = (state.run && state.run.question_count) || defaults.question_count;
  $("#scenario-count-note").textContent = scenarios ? `${scenarios} scenario(s) · set in Evaluation` : "";
  $("#question-count-note").textContent = perScenario ? `${perScenario} per scenario · set in Evaluation` : "";
  $("#context-block").classList.toggle("hidden", !needsContext());
  renderRunCallout(connection, mock, d);

  // Downloads follow the Node details toggle: on = the node columns (+ a Node accuracy sheet).
  const withNodes = state.nodeDetails && state.nodeColumns.length > 0;
  const query = withNodes ? "?nodes=true" : "";
  const xlsx = $("#download-xlsx");
  xlsx.classList.toggle("disabled", !state.runId);
  xlsx.href = state.runId ? `/api/runs/${state.runId}/results.xlsx${query}` : "#";
  xlsx.lastChild.textContent = withNodes ? "results.xlsx + node details" : "results.xlsx";
  const csv = $("#download-csv");
  csv.classList.toggle("disabled", !state.runId);
  csv.href = state.runId ? `/api/runs/${state.runId}/results.csv${query}` : "#";
  csv.lastChild.textContent = withNodes ? "CSV + node details" : "CSV";
  const kpiCsv = $("#download-kpis");
  kpiCsv.classList.toggle("disabled", !state.kpis);
  kpiCsv.href = state.kpis ? `/api/runs/${state.runId}/artifacts/kpis.csv` : "#";

  // run card + crumb
  const runId = $("#run-id");
  runId.className = state.runId ? "run-id" : "run-id muted";
  runId.textContent = state.runId || "No run started";
  $("#run-mode").replaceChildren(...(state.run ? [pill(grounded ? "Grounded" : "Ungrounded", grounded ? "blue" : "neutral")] : []));
  const sources = $("#run-sources");
  sources.replaceChildren();
  if (state.run) {
    const show = (value) => (value === "sample" ? "Sample" : value === "off" ? "Off" : value === "none" ? "none" : fileName(value) || "—");
    for (const [kind, label] of Object.entries(SOURCE_LABELS)) sources.append(el("dt", { text: label }), el("dd", { text: show(state.run.sources[kind]) }));
    sources.append(el("dt", { text: "Question complexity" }), el("dd", { text: state.run.question_complexity || "persona preference" }));
    const sel = state.run.metric_selection;
    sources.append(el("dt", { text: "Metrics" }), el("dd", { text: sel ? `${sel.selected_metrics.map(metricLabel).join(", ") || "none"}${sel.custom_inputs.length ? ` + ${sel.custom_inputs.length} custom` : ""}` : `legacy ${state.run.legacy_evaluation_profile || ""} profile` }));
    sources.append(el("dt", { text: "Answers from" }), el("dd", { text: connection ? connection.product_url : mock ? "Mock product" : `Configured adapter (${adapter})` }));
  }
  $("#crumb").replaceChildren(...(state.runId ? [el("span", { class: "sep", text: "/" }), el("code", { text: state.runId })] : []));

  // navigation status
  const k = state.kpis;
  const sel = frozenSelection();
  const metricCount = sel ? sel.selected_metrics.length + sel.custom_inputs.length : state.selectedMetrics.size;
  const navStatus = {
    setup: state.runId ? "Run created" : readiness().ok ? "Ready to start" : "Persona, product, reference",
    evaluation: `${plural(metricCount, "metric")}${!sel && customGiven() ? " + custom" : ""}${state.run ? (sel ? " · locked" : " · draft") : ""}`,
    connect: connection ? "Connected" : mock ? "Mock product" : "Not connected",
    run: `${completed} of ${STEPS.length} steps`,
    report: k ? `Accuracy ${pct(k.accuracy)}` : "Not available yet",
  };
  const navDone = { setup: Boolean(state.runId), evaluation: evaluationLocked(), connect: Boolean(connection || mock), run: completed === STEPS.length, report: Boolean(k) };
  for (const node of $$("[data-nav]")) {
    $("[data-nav-status]", node).textContent = navStatus[node.dataset.nav];
    node.classList.toggle("done", navDone[node.dataset.nav]);
  }
}
function maxStep() { return (state.config && state.config.web && state.config.web.max_step_count) || 100; }

function renderRunCallout(connection, mock, d) {
  const box = $("#run-callout");
  const go = (view, text) => el("a", { class: "btn btn-sm", href: `#${view}`, text });
  let node;
  if (!state.runId) node = callout("info", "No run yet.", "Complete the test setup and start a run first.", go("setup", "Go to test setup"));
  else if (!evaluationLocked()) node = callout("warn", "Evaluation not locked.", "Review the metrics and generation settings, then lock the evaluation before generating scenarios.", go("evaluation", "Go to evaluation"));
  else if (connection) node = callout("info", "Connected.", `Questions go to ${connection.product_url}.`);
  else if (mock) node = callout("warn", "Mock product (demo).", "Answers come from an AI stand-in, not from the real product.", go("connect", "Change"));
  else if (!d.has("execute")) node = callout("warn", "No product connected.", `Questions will go to the configured "${adapterName()}" adapter (test data), not to your product.`, go("connect", "Connect product"));
  else node = callout("warn", "No product connected.", `The answers in this run came from the configured "${adapterName()}" adapter (test data), not from your product. Connect the product and run "Ask the product" again.`, go("connect", "Connect product"));
  box.replaceChildren(...(node ? [node] : []));
}

function describe(step, detail) {
  if (step === "scenarios") return `${detail.accepted} accepted, ${detail.rejected} rejected${detail.reference_packs ? ` · ${detail.reference_packs} reference pack(s)` : ""}${detail.unavailable_metrics && detail.unavailable_metrics.length ? ` · ${detail.unavailable_metrics.length} custom metric(s) not compiled` : ""}`;
  if (step === "questions") return `${detail.accepted} questions, ${detail.rejected} rejected`;
  if (step === "execute") return `${detail.executions} answers via ${detail.product}${detail.resumed_from_question ? ` · resumed from question ${detail.resumed_from_question}` : ""}`;
  return `${detail.evaluations} evaluated · ${detail.bug_candidates} bug candidate(s)${detail.accuracy != null ? ` · accuracy ${pct(detail.accuracy)}` : ""}`;
}

function stepBody(step) {
  const body = {};
  if (step === "execute" && $("#start-from").value) body.start_from_question = Number($("#start-from").value);
  return body;
}

async function runStep(step) {
  const node = $(`.step[data-step="${step}"]`);
  node.classList.remove("done", "error", "ready"); node.classList.add("running");
  $(".step-status", node).replaceChildren(el("span", { class: "spinner" }), "Running");
  $(".step-result", node).textContent = "";
  const started = performance.now();
  try {
    const body = await postJson(`/api/runs/${state.runId}/steps/${step}`, stepBody(step));
    node.classList.remove("running");
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    $(".step-result", node).textContent = `${describe(step, body.detail)} · ${secs}s`;
    if (step === "execute") $("#start-from").value = "";
    for (const later of STEPS.slice(STEPS.indexOf(step) + 1)) {
      const laterNode = $(`.step[data-step="${later}"]`);
      laterNode.classList.remove("error");
      $(".step-result", laterNode).textContent = "";
    }
    applyRun(body);
    log(`${step}: ${describe(step, body.detail)} (${secs}s)`);
    for (const w of body.detail.warnings || []) log(`reference: ${w}`, true);
    return true;
  } catch (err) {
    node.classList.remove("running"); node.classList.add("error");
    $(".step-status", node).replaceChildren(icon("warn"), "Error");
    $(".step-result", node).textContent = err.message;
    log(`${step} failed: ${err.message}`, true);
    toast(`${human(step)} failed: ${err.message}`, "error");
    return false;
  }
}

async function runAll() {
  let ok = true;
  await withBusy("Running pipeline", async () => {
    for (const step of STEPS) {
      if (done().has(step)) continue;
      if (!(await runStep(step))) { ok = false; break; }
    }
  });
  if (ok && done().has("evaluate")) { toast("Evaluation complete"); showView("report"); }
}

function renderContracts() {
  const rows = questionRows();
  $("#contracts-card").classList.toggle("hidden", !rows.length);
  $("#contracts-table thead").replaceChildren(el("tr", {}, ["Question", "Success criteria", "Metric mapping"].map((h) => el("th", { text: h }))));
  $("#contracts-table tbody").replaceChildren(...rows.map((row) => {
    const tr = el("tr", { tabindex: "0" },
      el("td", { class: "q" }, el("b", { text: row.question }), el("small", { text: row.question_id })),
      el("td", { class: "wide" }, list(split(row.success_criteria))),
      el("td", {}, criteriaCell(row)));
    tr.addEventListener("click", () => openDrawer(row));
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openDrawer(row); } });
    return tr;
  }));
}

function criteriaCell(row) {
  const sheet = specItems(row);
  return list([
    ...mappingLines(row),
    ...(sheet.length ? [`Reference Spec: ${sheet.length} item(s) · see details`] : []),
  ]);
}

// --- report -----------------------------------------------------------------------------------
function applyRun(body) {
  state.run = body.state;
  state.rows = body.rows || [];
  state.scenarios = body.scenarios || [];
  state.packs = body.reference_packs || [];
  state.kpis = body.kpis || null;
  state.evaluations = body.evaluations || [];
  state.executions = body.executions || [];
  state.issues = body.issue_summary || null;
  // Node-level evaluation + RCA (D266): separate artifacts, absent unless the run turned it on.
  state.nodeReport = body.node_evaluation || null;
  state.rca = body.rca || null;
  if ("node_catalog_text" in body) state.nodeCatalogText = body.node_catalog_text || null;
  state.nodeColumns = body.node_columns || [];
  state.nodeRows = body.node_rows || {};
  state.questions = body.questions || [];
  state.metricConfig = body.metric_config || null;
  state.metricIds = body.metric_ids || [];
  state.guidance = body.evaluation_guidance || null;
  // Only the run endpoint reports the product login (memory-only); other replies keep it.
  if ("product_login" in body) state.productLogin = body.product_login || null;
  fillGuidance();
  fillNodeSettings();
  if (state.run && state.run.metric_selection) state.selectedMetrics = new Set(state.run.metric_selection.selected_metrics);
  renderConnection();
  renderReport(body);
  renderContracts();
  renderEvaluation();
  updateUi();
}

function questionRows() { return state.rows.filter((r) => r.question_id); }
function verdictCounts() {
  const rows = questionRows();
  const by = (v) => rows.filter((r) => r.final_verdict === v).length;
  return { pass: by("pass"), fail: by("fail"), inconclusive: by("inconclusive"), recorded: by("recorded_only") };
}
function activeMetrics() {
  if (state.metricIds.length) return state.metricIds;
  if (state.kpis && state.kpis.metrics.length) return state.kpis.metrics.map((x) => x.metric);
  if (state.run && state.run.metric_selection) return state.run.metric_selection.selected_metrics;
  return [];
}

function renderReport(body) {
  renderMeta();
  renderNotice();
  renderSummary();
  renderMetrics();
  renderIssues();
  renderBugs();
  renderNodes();
  renderRca();
  renderBreakdown();
  renderTable();
  const rejected = $("#rejected");
  rejected.replaceChildren();
  for (const r of body.rejected_scenarios || []) rejected.append(el("div", { class: "rejected-item" }, el("b", { text: `Scenario: ${r.payload.title || "(no title)"}` }), el("div", { text: r.reasons.join("; ") })));
  for (const r of body.rejected_questions || []) rejected.append(el("div", { class: "rejected-item" }, el("b", { text: `Question (${r.scenario_id}): ${r.payload.utterance || "(none)"}` }), el("div", { text: r.reasons.join("; ") })));
  if (!rejected.children.length) rejected.append(el("p", { class: "muted", text: "Nothing was rejected." }));
  $("#artifacts").replaceChildren(...(body.artifacts || []).map((name) => el("a", { class: "btn btn-sm", href: `/api/runs/${state.runId}/artifacts/${encodeURIComponent(name)}` }, icon("download"), name)));
}

function renderMeta() {
  const k = state.kpis;
  const run = state.run;
  const parts = [];
  if (k) parts.push(k.product_id, k.mode === "grounded" ? "Grounded (with reference data)" : "Ungrounded (no reference data)", k.selected_metrics.length ? plural(k.selected_metrics.length, "metric") : `legacy ${run && run.legacy_evaluation_profile ? run.legacy_evaluation_profile.toUpperCase() : ""} profile`, `${k.questions_asked} questions`, `Evaluated ${when(k.computed_at)}`);
  else if (run) parts.push(fileName(run.sources.product) || run.sources.product, `Started ${when(run.created_at)}`, "Results fill in as the steps complete.");
  $("#report-meta").textContent = parts.length ? parts.join("  ·  ") : "Run the tests to produce a report.";
}

function renderNotice() {
  const box = $("#report-notice");
  const k = state.kpis;
  const go = (view, text) => el("a", { class: "btn btn-sm", href: `#${view}`, text });
  let node = null;
  if (!state.runId) node = callout("info", "No report yet.", "Set up and run the tests to produce a report.", go("setup", "Go to test setup"));
  else if (!k) node = callout("info", "Evaluation has not run yet.", "Scenarios, questions and answers appear below as each step completes.", go("run", "Go to run tests"));
  else if (k.questions_asked && k.judged === 0) {
    const outcomes = Object.entries(k.outcomes).filter(([, n]) => n).map(([o, n]) => `${n} ${OUTCOME_LABELS[o] || o}`).join(", ");
    const example = questionRows().find((r) => r.product_outcome === "error" && r.product_message);
    node = callout("warn", "No answers could be judged.",
      el("div", {}, `Of ${k.questions_asked} question(s): ${outcomes}. Answers and substantive refusals are scored; unresolved clarifications, errors and timeouts are recorded only.`,
        example ? el("div", { class: "quote", text: `Product message: ${example.product_message}` }) : null),
      go("connect", "Check connection"));
  } else {
    const failed = (k.outcomes.error || 0) + (k.outcomes.timeout || 0);
    if (failed) node = callout("warn", `${failed} of ${k.questions_asked} question(s) got no answer.`, "Errors and timeouts lower availability and are not scored.");
  }
  const extra = k && k.compiler_failures && k.compiler_failures.length
    ? callout("warn", `${plural(k.compiler_failures.length, "custom metric")} could not be compiled.`, list(k.compiler_failures.map((f) => `${f.metric_id} (${f.provenance}): ${f.reason}`)))
    : null;
  box.replaceChildren(...[node, extra].filter(Boolean));
}

function tile(label, ...content) { return el("div", { class: "tile" }, el("div", { class: "tile-label", text: label }), ...content); }

function renderSummary() {
  const k = state.kpis;
  const c = verdictCounts();
  const total = c.pass + c.fail + c.inconclusive + c.recorded;
  const judged = c.pass + c.fail + c.inconclusive;
  const rate = k ? (k.accuracy != null ? k.accuracy : k.task_success_rate) : null;
  const ring = el("div", { class: `ring${rate == null ? " empty" : ""}`, style: `--p:${rate == null ? 0 : Math.round(rate * 100)}` }, el("span", { text: pct(rate) }));
  const accuracy = tile("Accuracy", el("div", { class: "tile-row" }, ring,
    el("div", {}, el("div", { class: "tile-value small", text: k ? `${c.pass} passed` : "—" }),
      el("div", { class: "tile-sub", text: k ? `${c.pass} of ${judged} evaluated answers` : "available after evaluation" }))),
  el("div", { class: "tile-sub", text: `Verdict: fails only on a proven serious problem; minor issues pass with their reason${k && k.verdict_policy ? ` (${k.verdict_policy})` : ""}` }));

  const stack = el("div", { class: "stack" }, ...[["pass", c.pass], ["fail", c.fail], ["inconclusive", c.inconclusive], ["recorded", c.recorded]]
    .filter(([, n]) => n && total).map(([cls, n]) => el("div", { class: `c-${cls}`, style: `width:${(n / total) * 100}%`, title: `${cls}: ${n}` })));
  const legendItem = (cls, label, n) => el("span", {}, el("i", { class: `c-${cls}` }), label, el("b", { text: String(n) }));
  const verdicts = tile("Verdicts", stack, el("div", { class: "legend" },
    legendItem("pass", "Pass", c.pass), legendItem("fail", "Fail", c.fail),
    legendItem("inconclusive", "Inconclusive", c.inconclusive), legendItem("recorded", "Not judged", c.recorded)),
  el("div", { class: "tile-sub", text: `${questionRows().length} question(s) · ${new Set(state.rows.map((r) => r.scenario_id)).size} scenario(s)` }));

  const health = tile("Product availability", el("div", { class: "tile-value", text: k ? pct(k.availability) : "—" }),
    el("div", { class: "stat-pair" },
      el("div", {}, el("b", { text: k ? ms(k.latency_p50_ms) : "—" }), el("small", { text: "Median latency (p50)" })),
      el("div", {}, el("b", { text: k ? ms(k.latency_p95_ms) : "—" }), el("small", { text: "Slowest 5% (p95)" }))));

  const severities = k ? Object.entries(k.new_bugs_by_severity).filter(([, n]) => n).sort((a, b) => SEVERITY_RANK[b[0]] - SEVERITY_RANK[a[0]]) : [];
  const bugs = tile("New bug candidates", el("div", { class: "tile-value", text: k ? String(k.new_bugs) : "—" }),
    severities.length ? el("div", { class: "sev-row" }, severities.map(([sev, n]) => pill(`${n} ${sev}`, sev))) : null,
    el("div", { class: "tile-sub", text: k ? `${k.known_gap_bugs} more explained by known gaps` : "available after evaluation" }));
  $("#summary").replaceChildren(accuracy, verdicts, health, bugs);
}

function renderMetrics() {
  const k = state.kpis;
  const metrics = activeMetrics();
  $("#metric-cards").className = `metrics metrics-${Math.min(Math.max(metrics.length, 1), 4)}`;
  $("#metric-cards").replaceChildren(...metrics.map((name) => {
    const info = metricDef(name);
    const m = k && k.metrics.find((x) => x.metric === name);
    const head = el("div", { class: "metric-name", text: info.label });
    const desc = el("div", { class: "metric-desc", text: info.help });
    const statusCounts = m ? [["not applicable", m.not_applicable], ["cannot generate", m.cannot_generate], ["evidence unavailable", m.evidence_unavailable], ["inconclusive", m.inconclusive], ["error", m.evaluation_error], ["unavailable", m.unavailable || 0]]
      .filter(([, n]) => n).map(([label, n]) => `${n} ${label}`).join(" · ") : "";
    const notes = m && m.notes.length ? el("div", { class: "metric-desc", text: m.notes.join(" · ") }) : null;
    const mrr = name === "mrr" && k && k.mrr ? el("div", { class: "metric-desc", text: `Run MRR over ${plural(k.mrr.denominator, "question")}; ${k.mrr.excluded_missing_rank} excluded for missing rank, ${k.mrr.excluded_other} other exclusions` }) : null;
    if (!m || m.mean == null) {
      const reasons = m ? Object.keys(m.reasons || {}).slice(0, 2) : [];
      return el("div", { class: "metric na" }, head, desc, el("div", { class: "metric-value", text: "—" }), el("div", { class: "meter" }),
        el("div", { class: "metric-foot" }, el("span", { text: !k ? "Available after evaluation" : statusCounts || "No scored answers" })),
        reasons.length ? el("div", { class: "metric-desc", text: reasons.join(" | ") }) : null, notes, mrr);
    }
    const meterCls = m.mean >= 1 ? "good" : m.mean <= 0 ? "bad" : "";
    return el("div", { class: "metric" }, head, desc,
      el("div", { class: "metric-value" }, pct(m.mean), el("small", { text: `mean ${m.mean.toFixed(2)}` })),
      el("div", { class: `meter ${meterCls}` }, el("div", { style: `width:${Math.max(m.mean * 100, m.mean > 0 ? 2 : 0)}%` })),
      el("div", { class: "metric-foot" },
        el("span", { text: `${pct(m.pass_rate)} at full score` }),
        el("span", { text: `n = ${m.n}${statusCounts ? ` · ${statusCounts}` : ""}` })), notes, mrr);
  }));
}

// Bugs shown per category card; the rest are counted ("+N more") and reachable via the filter.
const MAX_CATEGORY_BUGS = 5;

function renderIssues() {
  // Bugs grouped into PM categories at evaluation time (issue_summary.json, D265).
  const block = $("#issues-block");
  const summary = state.issues;
  block.classList.toggle("hidden", !state.kpis);
  const entries = new Map(bugEntries().map((entry) => [entry.bug.bug_id, entry]));
  if (!entries.size) {
    $("#issues-sub").textContent = "";
    $("#issues").replaceChildren(el("div", { class: "empty-card", text: state.kpis ? "No issues were found in this run." : "" }));
    return;
  }
  if (!summary) {
    $("#issues-sub").textContent = "";
    $("#issues").replaceChildren(el("div", { class: "empty-card", text: "Bugs are not categorised for this run (evaluated before categories existed, or categorisation is turned off). Run Evaluate again to categorise them; the bug list is below." }));
    return;
  }
  const questions = new Set(summary.categories.flatMap((c) => c.question_ids));
  const left = summary.uncategorised_bug_ids.length;
  $("#issues-sub").replaceChildren(...[el("b", { text: `${summary.categories.length} ${summary.categories.length === 1 ? "category" : "categories"}` }),
    el("span", { text: `${plural(summary.bugs, "bug")}${questions.size ? ` across ${plural(questions.size, "question")}` : ""}` }),
    left ? el("span", { class: "issues-warn", title: summary.notes.join("\n"), text: `${plural(left, "bug")} not categorised (categorisation ${summary.status === "unavailable" ? "failed" : "incomplete"})` }) : null].filter(Boolean));
  const cards = summary.categories.map((category) => issueCard({
    id: category.category_id, name: category.name, description: category.description,
    severity: category.severity, bugIds: category.bug_ids, questionIds: category.question_ids,
  }, entries));
  if (left) {
    const ids = summary.uncategorised_bug_ids;
    const qs = [...new Set(ids.flatMap((id) => (entries.get(id) ? entries.get(id).questions : [])))];
    const worst = ids.reduce((best, id) => {
      const sev = entries.get(id) ? entries.get(id).severity : "low";
      return SEVERITY_RANK[sev] > SEVERITY_RANK[best] ? sev : best;
    }, "low");
    cards.push(issueCard({ id: "Uncategorised", name: "Not categorised", description: "The categorisation call failed for these bugs; see each bug below.", severity: worst, bugIds: ids, questionIds: qs }, entries));
  }
  $("#issues").replaceChildren(...cards);
}

function issueCard(category, entries) {
  const view = el("button", { class: "link-btn", type: "button", text: `View ${plural(category.questionIds.length, "failing question")}` });
  view.addEventListener("click", () => filterToQuestions(category.questionIds, `${category.id} · ${category.name}`));
  const bugs = category.bugIds.map((id) => entries.get(id)).filter(Boolean);
  const shown = bugs.slice(0, MAX_CATEGORY_BUGS).map(({ bug, questions, known }) => {
    const row = state.rows.find((r) => r.question_id === bug.question_id);
    const link = el("button", { class: "issue-bug", type: "button", title: bug.description, text: `${bug.bug_id} · ${bug.title}` });
    if (row) link.addEventListener("click", () => openDrawer(row));
    return el("li", {}, link, el("span", { class: "issue-bug-meta", text: ` ${plural(questions.length, "question")}` }), known ? pill("known gap", "neutral") : null);
  });
  const more = bugs.length - shown.length;
  return el("div", { class: `issue sev-${category.severity}` },
    el("div", { class: "issue-head" },
      el("span", { class: "issue-id", text: category.id }),
      el("span", { class: "issue-pills" }, pill(category.severity, category.severity))),
    el("div", { class: "issue-title", text: category.name }),
    el("div", { class: "issue-action", text: category.description }),
    el("ul", { class: "issue-examples" }, ...shown, more > 0 ? el("li", { text: `+${more} more` }) : null),
    el("div", { class: "issue-foot" }, el("span", { text: `${plural(bugs.length, "bug")} · ${plural(category.questionIds.length, "affected question")}` })),
    view);
}

// Review finding categories (D278): chip label and what the category means.
const REVIEW_LABELS = {
  answer_eval_missed_issue: ["Answer evaluation may have missed an issue", "The run that produced the answer failed its own requirements, yet the answer passed: compare the answer evaluation with the node's failed checks."],
  internal_node_defect_answer_ok: ["Internal node defect, answer OK", "A checking node raised a false issue (or a run the product later replaced failed); the final answer was right: a node quality problem."],
  node_eval_possible_false_positive: ["Node failed, answer OK: check the judgement", "An intermediate node failed while the answer passed: either a real defect later steps recovered from, or a Node Judge error."],
  trace_current_date_mismatch: ["Date source mismatch", "A node was given another 'today' than the trace's current date, or the trace's date is stale: date windows differ for that reason."],
  product_contract_mismatch: ["Node file vs product mismatch", "Only exact values of the node instructions failed: the product or the node file changed."],
};

function filterToQuestions(ids, label) {
  state.filterIds = new Set(ids);
  state.filterLabel = label;
  state.filter = "all";
  for (const x of $$("#filter button")) x.classList.toggle("on", x.dataset.filter === "all");
  renderTable();
  $("#results-table").scrollIntoView({ behavior: "smooth", block: "start" });
}

function bugEntries() {
  // One entry per bug id: a root cause seen in several questions is ONE bug (D244).
  const byId = new Map();
  for (const ev of state.evaluations) {
    for (const bug of ev.bug_candidates) {
      const entry = byId.get(bug.bug_id) || { bug, questions: [], findings: [] };
      entry.questions.push(ev.question_id);
      entry.findings.push(...ev.findings.filter((f) => bug.finding_ids.includes(f.finding_id)));
      byId.set(bug.bug_id, entry);
    }
  }
  const out = [...byId.values()].map(({ bug, questions, findings }) => ({
    bug, questions: [...new Set(questions)],
    severity: findings.reduce((best, f) => (SEVERITY_RANK[f.severity] > SEVERITY_RANK[best] ? f.severity : best), "low"),
    known: findings.length > 0 && findings.every((f) => f.matches_known_gap),
  }));
  return out.sort((a, b) => SEVERITY_RANK[b.severity] - SEVERITY_RANK[a.severity] || a.bug.bug_id.localeCompare(b.bug.bug_id));
}

function renderBugs() {
  const block = $("#bugs-block");
  block.classList.toggle("hidden", !state.kpis);
  const entries = bugEntries();
  if (!entries.length) { $("#bugs").replaceChildren(el("div", { class: "empty-card", text: "No bug candidates in this run." })); return; }
  $("#bugs").replaceChildren(el("div", { class: "bug-list" }, entries.map(({ bug, questions, severity, known }) => {
    const row = state.rows.find((r) => r.question_id === bug.question_id);
    const button = el("button", { class: `bug sev-${severity}`, type: "button", title: bug.description },
      el("span", { class: "bug-ic" }, icon("bug")),
      el("span", {}, el("div", { class: "bug-title", text: bug.title }),
        el("div", { class: "bug-meta", text: `${bug.bug_id} · ${questions.join(", ")} · Reproduce: “${bug.reproduction_question}”` })),
      el("span", { class: "bug-side" }, known ? pill("known gap", "neutral") : null, pill(severity, severity)));
    if (row) button.addEventListener("click", () => openDrawer(row));
    return button;
  })));
}

function scoreChip(value, judged, status) {
  if (status && status !== "scored") return el("span", { class: `score ${status === "inconclusive" ? "mid" : "na"}`, title: human(status), text: NON_SCORED_LABELS[status] || human(status) });
  if (!value) return el("span", { class: "score na", text: judged ? "n/a" : "" });
  if (value === "inconclusive") return el("span", { class: "score mid", title: "inconclusive", text: "?" });
  const v = Number(value);
  if (Number.isNaN(v)) return el("span", { class: "score na", text: "n/a" });
  const cls = v >= 1 ? "good" : v <= 0 ? "bad" : "mid";
  return el("span", { class: `score ${cls}`, text: Number.isInteger(v) ? String(v) : v.toFixed(2).replace(/0$/, "") });
}

function renderBreakdown() {
  const k = state.kpis;
  const groups = k ? k[state.breakdownBy] || [] : [];
  const metrics = activeMetrics();
  $("#breakdown-block").classList.toggle("hidden", !k || (!k.by_task_type.length && !k.by_capability.length));
  const head = el("tr", {}, el("th", { text: state.breakdownBy === "by_task_type" ? "Task type" : "Capability" }), el("th", { class: "num", text: "Questions" }),
    el("th", { class: "num", text: "Judged" }), el("th", { class: "num", text: "Pass rate" }), metrics.map((m) => el("th", { class: "num", text: metricLabel(m) })));
  $("#breakdown-table thead").replaceChildren(head);
  $("#breakdown-table tbody").replaceChildren(...(groups.length ? groups.map((g) => el("tr", {},
    el("td", { text: human(g.group) }), el("td", { class: "num", text: String(g.questions) }), el("td", { class: "num", text: String(g.judged) }),
    el("td", { class: "num", text: pct(g.pass_rate) }),
    metrics.map((m) => el("td", { class: "num" }, scoreChip(g.metric_means[m] == null ? "" : String(Math.round(g.metric_means[m] * 100) / 100), g.judged > 0)))))
    : [el("tr", {}, el("td", { class: "empty", colspan: String(4 + metrics.length), text: "No data." }))]));
}

function mainColumns() {
  return [["question_id", "ID"], ["question", "Question"], ["success_criteria", "Success criteria"], ["product_outcome", "Outcome"], ["response_classification", "Response kind"], ["final_verdict", "Verdict"],
    ...activeMetrics().map((m) => [m, metricLabel(m)]), ["bug_ids", "Bug"]];
}

function matchesFilter(r) {
  if (state.filterIds && !state.filterIds.has(r.question_id)) return false;
  if (state.filter === "bugs") return Boolean(r.bug_ids);
  if (state.filter !== "all") return r.final_verdict === state.filter;
  return true;
}
function filteredRows() {
  const q = state.search.trim().toLowerCase();
  return state.rows.filter((r) => matchesFilter(r) && (!q || Object.values(r).some((v) => v && v.toLowerCase().includes(q))));
}

function renderFilterCounts() {
  const counts = {
    all: state.rows.length, fail: 0, inconclusive: 0, pass: 0, recorded_only: 0, bugs: state.rows.filter((r) => r.bug_ids).length,
  };
  for (const r of state.rows) if (r.final_verdict in counts) counts[r.final_verdict] += 1;
  for (const b of $$("#filter button")) {
    b.dataset.label = b.dataset.label || b.textContent;
    b.replaceChildren(b.dataset.label, el("span", { class: "count", text: String(counts[b.dataset.filter]) }));
  }
  const chip = $("#issue-filter");
  if (state.filterIds) {
    const clear = el("button", { class: "icon-btn small", type: "button", "aria-label": "Clear issue filter" }, icon("close"));
    clear.addEventListener("click", () => { state.filterIds = null; state.filterLabel = ""; renderTable(); });
    chip.replaceChildren(el("span", { text: `Showing ${state.filterLabel}` }), clear);
    chip.classList.remove("hidden");
  } else chip.classList.add("hidden");
}

function nodeCell(key, value) {
  if (key.endsWith("_score")) {
    const n = Number(value.split(" ")[0]);
    if (value && !Number.isNaN(n)) return el("td", { class: "num nowrap" }, scoreChip(String(n), true), value.includes("runs") ? el("small", { class: "muted", text: ` ${value.slice(value.indexOf("("))}` }) : null);
    return el("td", { class: "nowrap muted", text: value });
  }
  if (key === "root_cause_node" && !value.startsWith("unattributed")) return el("td", { class: "nowrap", text: value });
  return value ? el("td", { class: "wide" }, el("div", { class: "clamp", title: value, text: value })) : el("td", {});
}

function renderTable() {
  renderFilterCounts();
  const all = state.allColumns && state.rows.length;
  const base = all
    ? Object.keys(state.rows[0]).filter((key) => state.rows.some((r) => r[key])).map((k) => [k, human(k)])
    : mainColumns();
  const showNodes = state.nodeDetails && state.nodeColumns.length > 0;
  $("#node-details-toggle").classList.toggle("hidden", !state.nodeColumns.length);
  const nodeKeys = new Set(showNodes ? state.nodeColumns.map(([key]) => key) : []);
  // Node details sit right after the verdict, so they are on screen without scrolling.
  const at = base.findIndex(([key]) => key === "final_verdict");
  const columns = !showNodes ? base : at < 0 ? [...base, ...state.nodeColumns]
    : [...base.slice(0, at + 1), ...state.nodeColumns, ...base.slice(at + 1)];
  const metrics = activeMetrics();
  const rows = filteredRows();
  $("#results-table thead").replaceChildren(el("tr", {}, columns.map(([key, label]) => el("th", { class: metrics.includes(key) && !all ? "num" : null, text: label }))));
  const body = $("#results-table tbody");
  if (!rows.length) {
    body.replaceChildren(el("tr", {}, el("td", { colspan: String(columns.length), class: "empty", text: state.rows.length ? "No rows match the filter." : "No results yet. Start a run and run the tests." })));
    return;
  }
  body.replaceChildren(...rows.map((row) => {
    const judged = row.final_verdict && row.final_verdict !== "recorded_only";
    const cells = columns.map(([key]) => {
      if (nodeKeys.has(key)) return nodeCell(key, (state.nodeRows[row.question_id] || {})[key] || "");
      const value = row[key] || "";
      if (all) {
        if (key === "final_verdict" && value) return el("td", { class: "nowrap" }, verdictPill(value), " ", cutBadge(rowEvaluation(row)));
        if (value.length <= 40 && !value.includes("\n")) return el("td", { class: "nowrap", text: value });
        return el("td", { class: "wide" }, el("div", { class: "clamp", text: value }));
      }
      if (key === "question") {
        return el("td", { class: "q" }, el("b", { text: value || row.scenario_title }), el("small", { text: value ? row.scenario_title : "Scenario without a question yet" }));
      }
      if (key === "success_criteria") return el("td", { class: "wide" }, el("div", { class: "clamp", text: split(value).join("\n") }));
      if (key === "response_classification") return el("td", { class: "nowrap", text: human(value) });
      if (key === "final_verdict") return el("td", { class: "nowrap" }, value ? verdictPill(value) : "", value ? " " : "", cutBadge(rowEvaluation(row)));
      if (key === "product_outcome") return el("td", { class: "nowrap" }, value ? el("span", { class: `outcome ${value}`, text: OUTCOME_LABELS[value] || value }) : "");
      if (key === "question_id" || key === "bug_ids") return el("td", { class: "id", text: split(value).join(", ") });
      if (metrics.includes(key)) return el("td", { class: "num" }, scoreChip(value, judged, row[`${key}_status`]));
      return el("td", { text: value });
    });
    const tr = el("tr", { tabindex: "0" }, cells);
    tr.addEventListener("click", () => openDrawer(row));
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openDrawer(row); } });
    return tr;
  }));
}

// --- recent runs ------------------------------------------------------------------------------
async function loadRecent() {
  try { state.recent = (await api("/api/runs")).runs || []; } catch (err) { state.recent = []; log(`Could not list runs: ${err.message}`, true); }
  renderRecent();
}

function renderRecent() {
  $("#recent-card").classList.toggle("hidden", !state.recent.length);
  $("#recent-table thead").replaceChildren(el("tr", {}, ["Run", "Started", "Product", "Metrics", "Complexity", "Mode", "Progress", "Accuracy", ""].map((h) => el("th", { text: h }))));
  $("#recent-table tbody").replaceChildren(...state.recent.map((r) => {
    const steps = r.steps_done.filter((s) => STEPS.includes(s)).length;
    const grounded = r.sources.reference && r.sources.reference !== "off";
    const href = `${location.pathname}?run=${encodeURIComponent(r.run_id)}#${r.steps_done.includes("evaluate") ? "report" : "run"}`;
    const accuracy = r.accuracy != null ? r.accuracy : r.task_success_rate;
    return el("tr", {},
      el("td", { class: "id" }, r.run_id, r.run_id === state.runId ? el("span", { class: "muted", text: "  (open)" }) : null),
      el("td", { class: "nowrap", text: when(r.created_at) }),
      el("td", { text: r.product_id || (r.sources.product === "sample" ? "default" : fileName(r.sources.product)) }),
      el("td", {}, r.legacy_evaluation_profile ? pill(`legacy ${r.legacy_evaluation_profile}`, "neutral") : el("span", { text: `${r.selected_metrics.length}${r.custom_metrics ? ` + ${r.custom_metrics} custom` : ""}` })),
      el("td", { text: r.question_complexity || "persona" }),
      el("td", {}, pill(grounded ? "grounded" : "ungrounded", grounded ? "blue" : "neutral")),
      el("td", {}, r.steps_done.includes("evaluate") ? pill("evaluated", "ok") : el("span", { class: "muted", text: `${steps} of ${STEPS.length} steps` })),
      el("td", { class: "nowrap", text: accuracy == null ? "—" : `${pct(accuracy)} of ${r.judged}` }),
      el("td", {}, el("a", { class: "btn btn-sm", href, text: "Open" })));
  }));
}

// --- drawer -----------------------------------------------------------------------------------
function section(title, ...content) { return el("div", { class: "dsec" }, el("h3", {}, ...[].concat(title)), ...content); }
const tagChips = (tags) => (tags && tags.length ? el("span", { class: "tags" }, tags.map((t) => el("code", { class: "tag", text: t }))) : null);

function openDrawer(row) {
  const scenario = state.scenarios.find((s) => s.id === row.scenario_id);
  const question = state.questions.find((q) => q.question_id === row.question_id);
  // A question carries the pack it was generated with (evaluation_context.reference_spec).
  const spec = question && question.evaluation_context && question.evaluation_context.reference_spec;
  const pack = (spec && spec.pack) || (scenario && state.packs.find((p) => p.pack_id === scenario.reference_pack_id));
  const evaluation = state.evaluations.find((e) => e.question_id === row.question_id);
  const execution = state.executions.find((e) => e.question_id === row.question_id);
  $("#drawer-eyebrow").textContent = [row.question_id, row.scenario_id, row.mode, evaluation && evaluation.legacy_evaluation_profile ? `legacy ${evaluation.legacy_evaluation_profile}` : ""].filter(Boolean).join("  ·  ");
  $("#drawer-title").textContent = row.question || row.scenario_title;
  $("#drawer-verdict").replaceChildren(...[row.final_verdict ? verdictPill(row.final_verdict) : null, cutBadge(evaluation)].filter(Boolean).flatMap((p, i) => (i ? [" ", p] : [p])));
  // Reading order: what was asked -> what the product did -> how it was judged -> why
  // (findings, bugs) -> where it came from (scenario, reference pack).
  const parts = [];
  if (row.question_id && question && !question.evaluation_context) {
    parts.push(section("Question (legacy)", callout("warn", "Display only.", "Generated before the Evaluation Context: regenerate the questions step to execute or evaluate it."),
      el("pre", { text: JSON.stringify(question.legacy_expectations, null, 1) })));
  } else if (row.question_id) {
    const context = question ? question.evaluation_context : null;
    // A criterion no selected metric evaluates is a coverage gap (kept, never forced into a metric).
    const mapped = new Set(Object.values((context && context.metric_mapping) || {}).flatMap((m) => m.criteria || []));
    const hasMapping = context && Object.keys(context.metric_mapping || {}).length > 0;
    const criteria = context ? context.success_criteria.map((c) => el("span", {}, el("code", { class: "tag", text: c.id }), " ", c.requirement,
      c.observed_in ? el("small", { class: "muted", text: ` · observed in ${human(c.observed_in)}` }) : null,
      hasMapping && !mapped.has(c.id) ? pill("coverage gap", "warn") : null)) : split(row.success_criteria);
    parts.push(section("Question and evaluation context", kvList([
      ["Asked", row.question], ["Success criteria", criteria],
      ["Reference Spec", spec ? `${spec.pack_id} · ${spec.reference_id}` : "none (ungrounded)"],
      ["Metric mapping", mappingLines(row)],
    ])));
  }
  if (execution && execution.turns && execution.turns.length > 2) {
    parts.push(section(["Conversation", el("span", { class: "section-note", text: `session ${execution.session_id || "—"}` })],
      el("div", { class: "turns" }, execution.turns.map((t) => el("div", { class: `turn ${t.role}` },
        el("div", { class: "turn-meta", text: `${t.role} · ${human(t.kind)}${t.latency_ms != null ? ` · ${ms(t.latency_ms)}` : ""}` }),
        el("div", { class: "turn-msg", text: t.message }),
        t.options && t.options.length ? el("div", { class: "turn-meta", text: `Options: ${t.options.join(" · ")}` }) : null)))));
  }
  if (row.product_outcome) {
    const content = [kvList([["Outcome", OUTCOME_LABELS[row.product_outcome] || row.product_outcome], ["Product response type", row.product_response_type], ["Response kind", human(row.response_classification)],
      ["Answer", row.answer_text], ["Message", row.product_message], ["Tool calls", split(row.tool_calls)], ["Retrieved context", row.retrieved_context],
      ["Latency", row.latency_ms ? ms(Number(row.latency_ms)) : ""]])];
    for (const artifact of split(row.artifacts)) content.push(el("pre", { text: artifact }));
    const context = execution && execution.context;
    if (context && context.chunks && context.chunks.length) {
      content.push(el("details", { class: "raw" }, el("summary", { text: `Retrieved chunks (${context.chunks.length}${context.rank_exposed ? ", ranked" : ""})` }),
        el("pre", { text: context.chunks.map((c) => `${c.rank != null ? `#${c.rank} ` : ""}[${c.chunk_id}]${c.source_id ? ` (${c.source_id})` : ""} ${c.text}`).join("\n\n") })));
    }
    parts.push(section("Product response", ...content));
  }
  if (evaluation) parts.push(...evaluationSections(evaluation), ...detailSections(evaluation));
  parts.push(...nodeSections(row.question_id));
  parts.push(section(["Scenario", pill(row.mode, row.mode === "grounded" ? "blue" : "neutral")], kvList([
    ["Title", row.scenario_title], ["Business goal", row.business_goal],
    ["Persona task", scenario ? scenario.typical_task || "" : ""],
    ["Task / capability", scenario ? `${human(scenario.task_type)} · ${human(scenario.capability)}` : ""],
    ["Rationale", scenario ? scenario.capability_rationale : ""], ["Question intent", scenario ? scenario.question_intent : ""],
    ["Criteria guidance", scenario ? scenario.success_criteria : []],
  ])));
  if (pack) parts.push(packSection(pack));
  showDrawer(parts);
}

function showDrawer(parts) {
  $("#drawer-body").replaceChildren(...parts);
  $("#drawer-body").scrollTop = 0;
  $("#drawer").classList.remove("hidden"); $("#scrim").classList.remove("hidden");
  $("#drawer-close").focus();
}

function metricDetails(m) {
  const d = m.details || {};
  const out = [];
  if (d.factual_verification) out.push(`Factual verification: ${human(d.factual_verification)}${d.limitation ? ` - ${d.limitation}` : ""}`);
  if (d.reciprocal_rank != null) out.push(`Reciprocal rank ${d.reciprocal_rank}${d.first_relevant_rank ? ` (first relevant chunk at rank ${d.first_relevant_rank})` : " (no relevant chunk)"}`);
  if (d.required_information) out.push(...d.required_information.map((i) => `Required: ${i.item} - ${human(i.status)}${i.chunk_ids.length ? ` [${i.chunk_ids.join(", ")}]` : ""}`));
  if (d.disclosure) out.push(d.disclosure);
  if (d.citation_checks) out.push(...d.citation_checks.map((c) => `Citation ${c.citation}${c.chunk_id ? ` -> ${c.chunk_id}` : ""}: ${human(c.support)}`));
  if (m.missing_requirement && m.status !== "scored") out.push(`Missing: ${human(m.missing_requirement)}`);
  return out;
}

function evaluationSections(ev) {
  const names = activeMetrics().filter((m) => ev.metrics[m]).concat(Object.keys(ev.metrics).filter((m) => !activeMetrics().includes(m)));
  if (!names.length) {
    return [section(["Evaluation", verdictPill(ev.verdict || "recorded_only")], cutCallout(ev),
      ev.verdict ? callout("warn", "No scores.", "No selected metric produced a result; see the notes.")
        : callout("info", "Not judged.", `The product ${OUTCOME_LABELS[ev.product_outcome] || ev.product_outcome}. Unresolved clarifications, errors and timeouts are recorded but not scored.`),
      ev.notes.length ? kvList([["Notes", ev.notes]]) : null)];
  }
  const minis = el("div", { class: "mini-metrics" }, names.map((name) => {
    const m = ev.metrics[name];
    return el("div", { class: "mini" }, el("b", { text: metricLabel(name) }), scoreChip(m.score == null ? "" : String(m.score), true, m.status));
  }));
  const why = el("div", { class: "why" });
  for (const name of names) {
    const m = ev.metrics[name];
    const details = metricDetails(m);
    why.append(el("div", { class: "why-row" },
      el("div", { class: "why-head" }, el("b", { text: metricLabel(name) }),
        m.status === "scored" ? scoreChip(String(m.score), true) : pill(m.status, "neutral"), m.judge_group ? el("small", { class: "muted", text: ` ${human(m.judge_group)} judge` }) : null),
      el("div", { text: m.rationale }), m.score_explanation ? el("div", { class: "muted", text: m.score_explanation }) : null,
      m.evidence ? el("span", { class: "quote", text: m.evidence }) : null,
      (m.what_worked || []).length ? el("ul", { class: "worked" }, m.what_worked.map((x) => el("li", { text: x }))) : null,
      (m.what_didnt || []).length ? el("ul", { class: "didnt" }, m.what_didnt.map((x) => el("li", { text: x }))) : null,
      details.length ? list(details) : null,
      traceTable(m)));
  }
  return [section(["Evaluation", verdictPill(ev.verdict || "recorded_only")],
    ev.verdict_reason ? el("p", { class: "verdict-reason", text: ev.verdict_reason }) : null, cutCallout(ev), minis,
    el("h4", { text: "Why these scores" }), why,
    el("h4", { text: "Verdict details" }),
    kvList([["Response kind", ev.response_classification ? `${human(ev.response_classification)} (${human(ev.classification_source)})` : ""],
      ["Goal completion", ev.goal_completion ? `${human(ev.goal_completion.status)}: ${ev.goal_completion.reason}` : ""],
      ["Judge's own opinion", ev.llm_verdict ? verdictPill(ev.llm_verdict) : ""], ["Verdict policy", ev.verdict_policy],
      ["Failed requirements", ev.failed_requirements || []], ["Unresolved requirements", ev.unresolved_requirements || []],
      ["Limitations", ev.limitations || []], ["Evidence lookups", lookupLines(ev)], ["Notes", ev.notes]]))];
}

// Check-level decisions of one metric: what was compared, against which requirements and
// guidance, with which evidence, and the coverage (reforming: every score explained).
function traceTable(m) {
  if (!m.coverage && !(m.checks || []).length) return null;
  const c = m.coverage;
  const head = [
    m.comparison_basis ? `Compared: ${human(m.comparison_basis)}` : "",
    m.verification_method ? `Method: ${human(m.verification_method)}` : "",
    // Mapped coverage and additional (derived) defects are reported separately.
    c ? `Mapped requirements: ${c.evaluated}/${c.assigned} evaluated · ${c.passed} passed · ${c.failed} failed · ${c.not_applicable} n/a · ${c.unresolved} unresolved` : "",
    c && c.available_rules ? `Rules: ${c.applicable_rules} of ${c.available_rules} available applied` : "",
    c && c.derived ? `Additional checks outside the mapping: ${c.derived} (${c.derived_failed || 0} failed)` : "",
  ].filter(Boolean);
  const rows = (checks) => {
    const table = el("table", { class: "dtable" });
    for (const ch of checks) {
      table.append(el("tr", {}, el("td", { class: "fit" }, el("code", { class: "tag", text: ch.requirement_id }), " ", pill(ch.status, { passed: "pass", failed: "fail", unresolved: "warn" }[ch.status] || "neutral")),
        el("td", {}, ch.requirement ? el("div", { text: ch.requirement }) : null, el("div", { class: "muted", text: ch.reason }),
          ch.score_impact ? el("div", { class: "muted", text: `Score impact: ${ch.score_impact}` }) : null,
          tagChips([...(ch.observed_evidence_ids || []), ...(ch.guidance_ids || [])]))));
    }
    return table;
  };
  const mappedChecks = (m.checks || []).filter((ch) => ch.requirement_source !== "derived");
  const derivedChecks = (m.checks || []).filter((ch) => ch.requirement_source === "derived");
  const guidance = (m.guidance_applied || []).map((g) => `${g.guidance_id} (${human(g.guidance_type)}, ${g.source}): ${g.influence}`);
  const notApplicable = (m.not_applicable_rules || []).length ? kvList([["Rules not applicable", m.not_applicable_rules.join(", ")]]) : null;
  if (!(m.checks || []).length) {
    // No mapped requirement (e.g. Relevance: question vs response only): say so, no empty table.
    const basis = [m.comparison_basis ? `Compared: ${human(m.comparison_basis)}` : "", m.verification_method ? `Method: ${human(m.verification_method)}` : ""].filter(Boolean).join(" · ");
    return el("div", { class: "muted" }, `${basis}${basis ? " · " : ""}no mapped requirement`, notApplicable);
  }
  return el("details", { class: "raw" }, el("summary", { text: `Checks (${m.checks.length})` }), list(head),
    mappedChecks.length ? el("div", {}, el("b", { text: "Mapped requirements" }), rows(mappedChecks)) : null,
    derivedChecks.length ? el("div", {}, el("b", { text: "Additional checks (outside the mapping)" }), rows(derivedChecks)) : null,
    notApplicable, guidance.length ? kvList([["Guidance applied", guidance]]) : null);
}

function lookupLines(ev) {
  const rc = ev.reference_checks;
  if (!rc) return [];
  return [`Additional lookup performed: ${rc.additional_lookup_performed ? "yes" : "no"}`,
    ...(rc.lookup_trace || []).map((e) => `${e.evidence_id || "-"} ${e.round ? "requested by the judge" : "precomputed"} · ${human(e.request.tool)}: ${lookupStatus(e.result)}${e.used_in_judgment ? " · used in the judgment" : ""}`)];
}

function lookupStatus(r) {
  if (r.status) return human(r.status);
  const found = (r.rules || r.relationships || r.alternatives || []).length > 0;
  const missing = (r.not_found || []).length > 0;
  return found && missing ? "partly found" : found ? "found" : "not found";
}

function detailSections(ev) {
  const out = [];
  if ((ev.criteria_results || []).length) {  // evaluations written before check-level decisions
    const table = el("table", { class: "dtable" });
    for (const c of ev.criteria_results) {
      table.append(el("tr", {}, el("td", { class: "fit" }, c.tag ? el("code", { class: "tag", text: c.tag }) : null, " ", pill(c.status, c.status)),
        el("td", {}, el("div", { text: c.criterion }), el("div", { class: "muted", text: c.rationale }), c.evidence ? el("span", { class: "quote", text: c.evidence }) : null)));
    }
    out.push(section(["Success criteria", el("span", { class: "section-note", text: "shown for traceability; each feeds its matching metric" })], table));
  }
  if (ev.findings.length) {
    out.push(section([`Findings (${ev.findings.length})`, el("span", { class: "section-note", text: "verdict reason" })], ...ev.findings.map((f) => el("div", { class: `finding sev-${f.severity}` },
      el("div", { class: "finding-meta" }, pill(f.severity, f.severity), el("span", { text: `${f.finding_id} · ${metricLabel(f.category)} · evidence ${f.evidence_status}` }), f.matches_known_gap ? pill("known gap", "neutral") : null),
      el("div", { text: f.description }),
      el("div", { class: "exp" }, el("b", { text: "Expected: " }), f.expected_behavior),
      el("div", { class: "exp" }, el("b", { text: "Observed: " }), f.observed_behavior),
      f.evidence ? el("span", { class: "quote", text: f.evidence }) : null,
      tagChips(f.related_tags)))));
  }
  for (const bug of ev.bug_candidates) {
    out.push(section(["Bug candidate", pill(bug.status, "fail")], kvList([
      ["Id", bug.bug_id], ["Title", bug.title], ["Description", bug.description], ["Reproduce with", bug.reproduction_question],
      ["Product", bug.product_id], ["Findings", bug.finding_ids.join(", ")],
    ])));
  }
  return out;
}

function packDraft(pack) {
  if (pack.kind === "document_collection") return { documents: pack.documents.map((d) => ({ name: d.name, why: d.why })) };
  return {
    tables: pack.tables.map((t) => ({ table: t.name, columns: t.columns.map((c) => c.name), why: t.why })),
    joins: pack.joins.map((j) => ({ from: j.from, to: j.to })),
    rules: pack.rules.map((r) => r.id),
  };
}

function columnLine(c) {
  return `${c.name}${c.type ? ` (${c.type})` : ""}${c.description ? `: ${c.description}` : ""}${c.values && c.values.length ? ` [values: ${c.values.join(", ")}]` : ""}`;
}

function packSection(pack) {
  const content = [el("p", { class: "muted", text: "The answer key for this scenario, copied from your reference. Question generation and evaluation see this, not the whole reference." })];
  if (pack.kind === "document_collection") {
    content.push(...pack.documents.map((d) => el("div", { class: "pack-item" }, el("div", { class: "name", text: d.name }), el("div", { class: "muted", text: `Why: ${d.why}` }), el("span", { class: "quote", text: d.summary }))));
  } else {
    content.push(...pack.tables.map((t, i) => el("div", { class: "pack-item" },
      el("div", { class: "name" }, el("code", { class: "tag", text: `TABLE-${String(i + 1).padStart(2, "0")}` }), " ", t.name),
      el("div", { text: t.description || "(no description)" }), el("div", { class: "muted", text: `Why: ${t.why}` }),
      t.rules.length ? list(t.rules.map((r) => `Rule: ${r}`)) : null,
      t.columns.length ? el("span", { class: "quote", text: t.columns.map(columnLine).join("\n") }) : null)));
    if (pack.joins.length) content.push(el("h4", { text: "Joins" }), list(pack.joins.map((j, i) => `JOIN-${String(i + 1).padStart(2, "0")}  ${j.from} -> ${j.to} (${j.verified ? "verified" : "NOT verified"})`)));
    if (pack.rules.length) content.push(el("h4", { text: "Rules" }), list(pack.rules.map((r) => `RULE-${r.id}: ${r.rule}`)));
  }
  if (pack.rejected_items.length) content.push(el("h4", { text: "Dropped (not in the reference)" }), list(pack.rejected_items.map((d) => d.reason)));
  const editor = el("textarea", { rows: "14", class: "hidden", spellcheck: "false", "aria-label": "Cheat sheet picks (JSON)" });
  editor.value = JSON.stringify(packDraft(pack), null, 2);
  const save = el("button", { class: "btn btn-sm btn-primary hidden", type: "button", text: "Save cheat sheet" });
  const edit = el("button", { class: "btn btn-sm", type: "button", text: "Edit cheat sheet" });
  edit.addEventListener("click", () => { editor.classList.toggle("hidden"); save.classList.toggle("hidden"); edit.textContent = editor.classList.contains("hidden") ? "Edit cheat sheet" : "Cancel"; });
  save.addEventListener("click", () => withBusy(`Saving ${pack.pack_id}`, async () => {
    let draft;
    try { draft = JSON.parse(editor.value); } catch (err) { throw new Error(`Not valid JSON: ${err.message}`); }
    const body = await putJson(`/api/runs/${state.runId}/reference_packs/${pack.pack_id}`, draft);
    for (const later of STEPS.slice(1)) $(".step-result", $(`.step[data-step="${later}"]`)).textContent = "";
    applyRun(body);
    log(`${pack.pack_id} saved - questions, execute and evaluate must be run again`);
    toast(`${pack.pack_id} saved. Run questions, ask and evaluate again.`);
    closeDrawer();
  }));
  content.push(el("div", { class: "row-actions" }, edit, save), editor);
  return section(["Cheat sheet", el("span", { class: `pill pill-${pack.edited ? "warn" : "neutral"}`, text: pack.edited ? "edited" : pack.pack_id })], ...content);
}

function closeDrawer() { $("#drawer").classList.add("hidden"); $("#scrim").classList.add("hidden"); }

// --- boot -------------------------------------------------------------------------------------
async function boot() {
  try {
    state.config = await api("/api/config");
    $("#env").textContent = `${state.config.llm_provider} · ${state.config.llm_model} · adapter ${state.config.product_adapter}`;
    $("#env").title = `Judge / generator LLM: ${state.config.llm_provider} ${state.config.llm_model}. Default product adapter: ${state.config.product_adapter}.`;
    $("#scenario-count").value = state.config.scenario_count;
    $("#question-count").value = state.config.question_count;
    $("#scenario-count").max = String(maxStep());
    $("#question-count").max = String(maxStep());
    state.selectedMetrics = new Set(state.config.default_metrics || []);
    state.samples = await api("/api/samples");
  } catch (err) {
    log(`Could not load configuration: ${err.message}`, true);
    toast(`Could not load configuration: ${err.message}`, "error");
  }
  for (const box of $$("[data-preview-for]")) {
    const empty = $(".preview-empty", box);
    if (empty) box.dataset.empty = empty.textContent;
  }
  for (const kind of ["persona", "product", "reference", "reference_guide", "custom_metrics"]) for (const zone of $$("[data-drop]", panel(kind))) wireDrop(zone, (file) => onFile(kind, file));
  for (const b of $$("#persona-source button")) b.addEventListener("click", () => setPersonaSource(b.dataset.source));
  for (const b of $$("#instructions-source button")) b.addEventListener("click", () => setInstructionsSource(b.dataset.source));
  $("#use-reference").addEventListener("change", (e) => setUseReference(e.target.checked));
  $("#product-clear").addEventListener("click", () => clearUpload("product"));
  $("#reference-clear").addEventListener("click", () => clearUpload("reference"));
  $("#custom-clear").addEventListener("click", () => {
    if (!state.uploads.custom_metrics) state.removeSavedWorkbook = true;
    clearUpload("custom_metrics");
  });
  $("#lock-evaluation").addEventListener("click", lockEvaluation);
  $("#unlock-evaluation").addEventListener("click", unlockEvaluation);
  $("#custom-metrics-text").addEventListener("input", () => { renderEvaluation(); updateUi(); });
  $("#guidance-text").addEventListener("input", renderGuidance);
  $("#guidance-file").addEventListener("change", renderGuidance);
  $("#save-guidance").addEventListener("click", () => saveGuidance(false));
  $("#remove-guidance").addEventListener("click", () => saveGuidance(true));
  $("#reevaluate").addEventListener("click", reevaluate);
  $("#node-enabled").addEventListener("change", toggleNodes);
  wireDrop($("[data-node-contract-drop]"), setNodeContractFile);
  $("#node-api-url").addEventListener("input", renderNodeConnection);
  $("#node-connect").addEventListener("click", connectNodes);
  $("#node-disconnect").addEventListener("click", disconnectNodes);
  $("#save-nodes").addEventListener("click", () => saveNodes(true));
  $("#run-nodes").addEventListener("click", runNodeEvaluation);
  $("#node-text").addEventListener("input", renderNodeSettings);
  $("#node-file").addEventListener("change", renderNodeSettings);
  $("#node-example").addEventListener("click", async (e) => {
    e.preventDefault();
    try { $("#node-text").value = await (await fetch("/api/node-template")).text(); renderNodeSettings(); }
    catch (err) { toast(`Could not load the example: ${err.message}`, "error"); }
  });
  for (const b of $$("#context-source button")) b.addEventListener("click", () => setContextSource(b.dataset.source));
  setContextSource("response_field");
  $("#question-complexity").addEventListener("change", (e) => { state.questionComplexity = e.target.value; });
  $("#create-run").addEventListener("click", createRun);
  wireDrop($("[data-contract-drop]"), setContractFile);
  for (const b of $$("#contract-source button")) b.addEventListener("click", () => setContractSource(b.dataset.source));
  $("#product-url").addEventListener("input", updateUi);
  $("#connect").addEventListener("click", connect);
  $("#disconnect").addEventListener("click", disconnect);
  $("#run-all").addEventListener("click", runAll);
  for (const node of $$(".step[data-step]")) $(".step-btn", node).addEventListener("click", () => withBusy(`Running ${node.dataset.step}`, () => runStep(node.dataset.step)));
  $("#step-nodes").addEventListener("click", () => runNodeEvaluation({ stay: true }));
  $("#step-rca").addEventListener("click", runRca);
  for (const b of $$("#filter button")) b.addEventListener("click", () => {
    state.filter = b.dataset.filter;
    for (const x of $$("#filter button")) x.classList.toggle("on", x === b);
    renderTable();
  });
  for (const b of $$("#breakdown-by button")) b.addEventListener("click", () => {
    state.breakdownBy = b.dataset.by;
    for (const x of $$("#breakdown-by button")) x.classList.toggle("on", x === b);
    renderBreakdown();
  });
  $("#search").addEventListener("input", (e) => { state.search = e.target.value; renderTable(); });
  $("#all-columns").addEventListener("change", (e) => { state.allColumns = e.target.checked; renderTable(); });
  // A browser may restore a ticked checkbox after a reload: start from what is shown.
  state.nodeDetails = $("#node-details").checked;
  state.allColumns = $("#all-columns").checked;
  $("#node-details").addEventListener("change", (e) => { state.nodeDetails = e.target.checked; renderTable(); updateUi(); });
  $("#report-run-nodes").addEventListener("click", () => runNodeEvaluation({ stay: true }));
  $("#run-rca").addEventListener("click", runRca);
  $("#print").addEventListener("click", () => window.print());
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#scrim").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
  window.addEventListener("hashchange", () => showView(location.hash.slice(1)));
  $("#new-run").href = `${location.pathname}#setup`;
  setPersonaSource(sample("persona") ? "sample" : "upload");
  setUseReference(Boolean(sample("reference")));
  setInstructionsSource("none");
  renderInput("product");
  renderInput("custom_metrics");

  const fromUrl = new URLSearchParams(location.search).get("run");
  let initial = location.hash.slice(1);
  if (fromUrl) {
    state.runId = fromUrl;
    try {
      applyRun(await api(`/api/runs/${encodeURIComponent(fromUrl)}`));
      $("#persona-queries").value = state.run.persona_queries.join(String.fromCharCode(10));
      loadEvaluationDraft();
      log(`Reopened run ${fromUrl}`);
      if (!VIEWS.includes(initial)) initial = done().has("evaluate") ? "report" : "run";
    } catch (err) {
      state.runId = null;
      log(`Could not reopen ${fromUrl}: ${err.message}`, true);
      toast(`Could not reopen ${fromUrl}: ${err.message}`, "error");
    }
  }
  if (!state.run) renderReport({});
  renderEvaluation();
  updateUi();
  showView(initial, { scroll: false });
  loadRecent();
}

boot();
