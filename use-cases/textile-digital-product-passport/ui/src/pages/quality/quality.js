/* Quality-report ingestion page (batch): upload many PDFs -> one card per
   document. Each card polls its own job to AWAITING_REVIEW, lets the user
   review/override the detected codes + resolved products, then confirm/reject.
   Concurrency is capped server-side (QUALITY_REPORT_BATCH_SIZE); surplus jobs
   sit at QUEUED ("Queued") until a slot frees. The chat rail binds to the first
   resolved product across all cards. */
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Label.js";
import "@ui5/webcomponents/dist/Input.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/Panel.js";
import "@ui5/webcomponents/dist/Tag.js";
import "@ui5/webcomponents/dist/MessageStrip.js";

import {
  uploadQualityReport,
  getQualityJob,
  getQualityDraft,
  patchQualityDraft,
  confirmQualityJob,
  rejectQualityJob
} from "../../services/api.js";
import { mountAgentChat } from "../../modules/agent-chat.js";
import { draftReviewText, parseMaterialIds, pendingDraftCorrection } from "../../modules/quality-draft.js";

const REVIEW = "AWAITING_REVIEW";
const TERMINAL = new Set(["SUCCEEDED", "FAILED", "REJECTED"]);
// States the poller keeps polling; AWAITING_REVIEW and terminal states are not
// polled (they only change through a user action, which re-arms the poller).
const POLL_STATES = new Set(["QUEUED", "RUNNING", "PENDING", "COMMITTING"]);
const POLL_MS = 1500;

// jobs: Map<jobId, {fileName, status, progressCurrent, progressTotal, draft,
//                   error, dom}>. dom holds per-card element references so we
// avoid global id collisions across N cards.
const state = { jobs: new Map(), poll: null, chat: null };

export default function initQualityPage() {
  clearInterval(state.poll);
  state.jobs = new Map();
  state.poll = null;

  // Chat scoped to the first resolved product found across all cards.
  state.chat = mountAgentChat(document.getElementById("chat-rail"), {
    getSubject: () => {
      for (const job of state.jobs.values()) {
        const first = (job.draft?.resolved || []).find((r) => r.identifier);
        if (!first) continue;
        const type = String(first.subject_type || "").includes("variant")
          ? "variant"
          : "model";
        return { type, id: first.identifier };
      }
      return null;
    }
  });

  document.getElementById("upload-btn").addEventListener("click", onUpload);
  document.getElementById("confirm-all-btn").addEventListener("click", onConfirmAll);
}

/* ------------------------------ upload ------------------------------ */

async function onUpload() {
  const input = document.getElementById("pdf-input");
  const files = Array.from(input.files || []);
  if (!files.length) {
    setStatus("Choose one or more PDFs first.");
    return;
  }
  const button = document.getElementById("upload-btn");
  button.loading = true;
  setStatus(`Uploading ${files.length} file(s)…`);
  show("jobs-panel");

  // Fire every upload; the server semaphore throttles the actual extractions.
  const results = await Promise.allSettled(files.map((file) => uploadOne(file)));
  const failures = results.filter((r) => r.status === "rejected").length;
  setStatus(
    failures
      ? `Uploaded ${files.length - failures}/${files.length}; ${failures} failed to upload.`
      : `Uploaded ${files.length} file(s).`
  );
  button.loading = false;
  input.value = "";
  ensurePolling();
  refreshSummary();
}

async function uploadOne(file) {
  const job = await uploadQualityReport(file);
  addJob(job.job_id, file.name);
}

function addJob(jobId, fileName) {
  const model = {
    fileName,
    status: "QUEUED",
    progressCurrent: 0,
    progressTotal: 0,
    draft: null,
    error: null,
    dom: null
  };
  state.jobs.set(jobId, model);
  model.dom = buildCard(jobId, model);
  document.getElementById("job-list").appendChild(model.dom.root);
  renderCard(jobId);
}

/* ------------------------------ polling ------------------------------ */

function ensurePolling() {
  const anyActive = [...state.jobs.values()].some((j) => POLL_STATES.has(j.status));
  if (!anyActive) {
    clearInterval(state.poll);
    state.poll = null;
    return;
  }
  if (state.poll) return;
  state.poll = setInterval(pollTick, POLL_MS);
}

async function pollTick() {
  const active = [...state.jobs.entries()].filter(([, j]) => POLL_STATES.has(j.status));
  if (!active.length) {
    ensurePolling();
    return;
  }
  await Promise.allSettled(
    active.map(async ([jobId, model]) => {
      try {
        const job = await getQualityJob(jobId);
        model.status = job.status;
        model.progressCurrent = job.progress_current || 0;
        model.progressTotal = job.progress_total || 0;
        model.observationCount = job.observation_count || 0;
        model.reportNumber = job.report_number;
        model.error = job.error_message || null;
        if (job.status === REVIEW && !model.draft) {
          await loadDraft(jobId);
        }
        renderCard(jobId);
      } catch (error) {
        model.status = "FAILED";
        model.error = error.message;
        renderCard(jobId);
      }
    })
  );
  ensurePolling();
  refreshSummary();
}

async function loadDraft(jobId) {
  const model = state.jobs.get(jobId);
  model.draft = await getQualityDraft(jobId);
  state.chat?.refreshSubjectLabel?.();
}

/* --------------------------- card rendering --------------------------- */

function buildCard(jobId, model) {
  const root = document.createElement("div");
  root.className = "quality-card";

  const head = document.createElement("div");
  head.className = "quality-card-head";
  const name = document.createElement("span");
  name.className = "quality-card-name";
  name.textContent = model.fileName;
  const statusTag = document.createElement("ui5-tag");
  const progress = document.createElement("span");
  progress.className = "quality-card-progress";
  head.append(name, statusTag, progress);

  // Review section (revealed at AWAITING_REVIEW).
  const review = document.createElement("div");
  review.className = "quality-review";
  review.style.display = "none";

  const reportLabel = document.createElement("ui5-label");
  reportLabel.textContent = "Report number";
  const reportInput = document.createElement("ui5-input");

  const matLabel = document.createElement("ui5-label");
  matLabel.textContent = "Material codes (comma-separated)";
  const materialInput = document.createElement("ui5-input");

  const resolvedLabel = document.createElement("ui5-label");
  resolvedLabel.textContent = "Resolved products";
  const resolvedList = document.createElement("div");

  const findingText = document.createElement("ui5-text");
  findingText.className = "quality-finding";

  // Warning shown when Confirm saved unsaved edits instead of committing.
  const notice = document.createElement("ui5-message-strip");
  notice.setAttribute("design", "Critical");
  notice.setAttribute("hide-close-button", "");
  notice.style.display = "none";
  notice.style.marginTop = "0.5rem";

  const actions = document.createElement("div");
  actions.className = "stat-row";
  actions.style.marginTop = "0.5rem";
  const reresolveBtn = document.createElement("ui5-button");
  reresolveBtn.setAttribute("icon", "synchronize");
  reresolveBtn.textContent = "Re-resolve";
  const spacer = document.createElement("div");
  spacer.style.flex = "1 1 auto";
  const rejectBtn = document.createElement("ui5-button");
  rejectBtn.setAttribute("design", "Negative");
  rejectBtn.textContent = "Reject";
  const confirmBtn = document.createElement("ui5-button");
  confirmBtn.setAttribute("design", "Positive");
  confirmBtn.setAttribute("icon", "accept");
  confirmBtn.textContent = "Confirm & commit";
  actions.append(reresolveBtn, spacer, rejectBtn, confirmBtn);

  review.append(
    reportLabel, reportInput, matLabel, materialInput,
    resolvedLabel, resolvedList, findingText, notice, actions
  );

  const resultText = document.createElement("ui5-text");
  resultText.className = "quality-card-result";
  resultText.style.display = "none";

  root.append(head, review, resultText);

  reresolveBtn.addEventListener("click", () => onReresolve(jobId));
  confirmBtn.addEventListener("click", () => onConfirm(jobId));
  rejectBtn.addEventListener("click", () => onReject(jobId));

  return {
    root, statusTag, progress, review, reportInput, materialInput,
    resolvedList, findingText, notice, resultText, reresolveBtn, confirmBtn,
    rejectBtn
  };
}

function renderCard(jobId) {
  const model = state.jobs.get(jobId);
  const dom = model.dom;
  const { design, label } = statusChip(model);
  dom.statusTag.setAttribute("design", design);
  dom.statusTag.textContent = label;

  if (model.status === "RUNNING" && model.progressTotal) {
    dom.progress.textContent = `${model.progressCurrent}/${model.progressTotal}`;
  } else {
    dom.progress.textContent = "";
  }

  const reviewing = model.status === REVIEW;
  dom.review.style.display = reviewing ? "" : "none";
  if (reviewing && model.draft && !dom.reviewPopulated) {
    dom.reportInput.value = model.draft.report_number || "";
    dom.materialInput.value = (model.draft.material_ids || []).join(", ");
    renderResolved(dom.resolvedList, model.draft.resolved || []);
    dom.findingText.textContent = draftReviewText(model.draft);
    dom.reviewPopulated = true;
  }

  const terminal = TERMINAL.has(model.status);
  dom.resultText.style.display = terminal ? "" : "none";
  if (terminal) {
    dom.resultText.textContent =
      model.status === "SUCCEEDED"
        ? `Committed${model.reportNumber ? ` report ${model.reportNumber}` : ""}. ${model.observationCount || 0} observations loaded.`
        : `${model.status}: ${model.error || "no detail"}`;
  }
}

function statusChip(model) {
  switch (model.status) {
    case "QUEUED":
    case "PENDING":
      return { design: "Neutral", label: "Queued" };
    case "RUNNING":
      return { design: "Information", label: "Extracting" };
    case REVIEW:
      return { design: "Information", label: "Awaiting review" };
    case "COMMITTING":
      return { design: "Information", label: "Committing" };
    case "SUCCEEDED":
      return { design: "Positive", label: "Committed" };
    case "REJECTED":
      return { design: "Critical", label: "Rejected" };
    default:
      return { design: "Critical", label: "Failed" };
  }
}

function renderResolved(container, links) {
  container.innerHTML = "";
  if (!links.length) {
    const tag = document.createElement("ui5-tag");
    tag.setAttribute("design", "Critical");
    tag.textContent = "No product resolved — will attach as dangling link";
    container.appendChild(tag);
    return;
  }
  for (const link of links) {
    const tag = document.createElement("ui5-tag");
    tag.setAttribute("design", link.exists_in_active_dpp ? "Positive" : "Critical");
    tag.textContent = `${link.subject_type || "?"}: ${link.identifier}${
      link.exists_in_active_dpp ? "" : " (not in active DPP)"
    }`;
    tag.style.marginRight = "0.35rem";
    container.appendChild(tag);
  }
}

/* ------------------------------ actions ------------------------------ */

/** Save one correction payload to the draft and re-render the resolution. */
async function applyCorrection(jobId, payload) {
  const model = state.jobs.get(jobId);
  const dom = model.dom;
  model.draft = await patchQualityDraft(jobId, payload);
  dom.notice.style.display = "none";
  renderResolved(dom.resolvedList, model.draft.resolved || []);
  dom.findingText.textContent = draftReviewText(model.draft);
  state.chat?.refreshSubjectLabel?.();
}

async function onReresolve(jobId) {
  const dom = state.jobs.get(jobId).dom;
  dom.reresolveBtn.loading = true;
  try {
    const reportNumber = dom.reportInput.value.trim();
    await applyCorrection(jobId, {
      report_number: reportNumber || null,
      material_ids: parseMaterialIds(dom.materialInput.value)
    });
  } catch (error) {
    dom.findingText.textContent = `Error: ${error.message}`;
  } finally {
    dom.reresolveBtn.loading = false;
  }
}

async function onConfirm(jobId) {
  const model = state.jobs.get(jobId);
  const dom = model.dom;
  dom.confirmBtn.loading = true;
  try {
    // Confirm commits the stored draft only. Unsaved edits are saved first
    // and the commit is held back, so the reviewer sees the re-resolved
    // products before anything reaches the knowledge graph.
    const correction = pendingDraftCorrection(
      model.draft,
      dom.reportInput.value,
      dom.materialInput.value
    );
    if (correction) {
      await applyCorrection(jobId, correction);
      dom.notice.textContent =
        "Corrections saved. Review the resolved products, then click Confirm & commit again.";
      dom.notice.style.display = "";
      return;
    }
    await confirmQualityJob(jobId);
    model.status = "COMMITTING";
    renderCard(jobId);
    ensurePolling();
  } catch (error) {
    dom.findingText.textContent = `Error: ${error.message}`;
  } finally {
    dom.confirmBtn.loading = false;
  }
  refreshSummary();
}

async function onReject(jobId) {
  const model = state.jobs.get(jobId);
  try {
    const job = await rejectQualityJob(jobId);
    model.status = TERMINAL.has(job.status) ? job.status : "REJECTED";
    model.error = job.error_message || null;
    renderCard(jobId);
  } catch (error) {
    model.dom.findingText.textContent = `Error: ${error.message}`;
  }
  refreshSummary();
}

async function onConfirmAll() {
  const reviewing = [...state.jobs.entries()].filter(
    ([, j]) => j.status === REVIEW
  );
  for (const [jobId] of reviewing) {
    await onConfirm(jobId);
  }
}

/* ------------------------------ helpers ------------------------------ */

function refreshSummary() {
  const jobs = [...state.jobs.values()];
  const by = (s) => jobs.filter((j) => j.status === s).length;
  const reviewing = by(REVIEW);
  const parts = [
    `${jobs.length} document(s)`,
    `${by("QUEUED") + by("PENDING")} queued`,
    `${by("RUNNING")} extracting`,
    `${reviewing} awaiting review`,
    `${by("SUCCEEDED")} committed`
  ];
  setText("jobs-summary", parts.join(" · "));
  const confirmAll = document.getElementById("confirm-all-btn");
  confirmAll.style.display = reviewing ? "" : "none";
}

function setStatus(text) {
  setText("upload-status", text);
}
function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text ?? "";
}
function show(id) {
  const el = document.getElementById(id);
  if (el) el.style.display = "";
}
