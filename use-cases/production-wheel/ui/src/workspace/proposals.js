/**
 * Plant-profile change proposals made by the Workspace Assistant.
 *
 * The assistant validates a change and emits a `profile_proposal` chat event; nothing
 * is saved until the user clicks Approve on the card rendered here. A card carries one
 * typed change (`change`) or several (`changes`, saved together as one revision).
 * Approve posts them to `/api/plant-profiles/{id}/changes` with the revision the
 * proposal was made against. The server applies a card that only adds new rules on top
 * of a newer revision; any other card on a profile edited in the meantime is rejected
 * instead of overwriting it.
 * The Settings constraint list reuses `ruleSummary` and `changeRequest` for removals.
 */
import { el } from "./dom.js";
import { describeSapPatch } from "./sap_settings_form.js";
import { coverageBasisLabel, matrixModeLabel, pvModeLabel, volumeMatchingLabel } from "./vocabulary.js";

const ACTION_LABELS = {
  add_constraint: "Add constraint",
  replace_constraint: "Change constraint",
  remove_constraint: "Remove constraint",
  set_constraint_enabled: "Toggle constraint",
  update_settings: "Change profile settings",
};

/**
 * Describe one typed business rule for people.
 * @param {object} rule Profile rule with constraint_id, kind, scope, description, source_text.
 * @returns {{title: string, meta: string, source: string}} Display strings.
 */
export function ruleSummary(rule) {
  const scope = rule.scope || {};
  const where = [scope.plant && `plant ${scope.plant}`, scope.sefi && `SEFI ${scope.sefi}`].filter(Boolean).join(", ") || "whole profile";
  let kind = "Rule for every group";
  if (rule.kind === "selection_bound") {
    kind = "Limit across selected groups";
  } else if (rule.kind === "utilization_balance") {
    const mode = rule.enforcement === "hard" ? "hard" : "soft/elastic";
    const parts = [];
    if (rule.max_spread != null) parts.push(`spread <= ${Math.round(rule.max_spread * 1000) / 10} pp`);
    if (rule.max_utilization != null) parts.push(`peak <= ${Math.round(rule.max_utilization * 1000) / 10}%`);
    const bucketCount = Array.isArray(rule.buckets) ? rule.buckets.length : 0;
    kind = `Utilization balance (${mode}, ${bucketCount} buckets${parts.length ? `, ${parts.join(", ")}` : ""})`;
  }
  const deactivatedSuffix = rule.enabled === false ? " · Deactivated" : "";
  return {
    title: rule.description || rule.constraint_id,
    meta: `${rule.constraint_id} · ${kind} · ${where}${deactivatedSuffix}`,
    source: rule.source_text || "",
  };
}

/**
 * Build the HTTP request that applies one change, or several as one revision.
 * @param {string} profileId Profile to change.
 * @param {number} revision Revision the change was proposed or reviewed against.
 * @param {object | object[]} change Typed ProfileChange ({action, constraint | constraint_id | settings | matrix_rows}),
 *   or a list of them saved together (all or nothing).
 * @returns {{path: string, body: object}} POST path and JSON body (`change` or `changes`).
 */
export function changeRequest(profileId, revision, change) {
  const body = Array.isArray(change) ? { revision, changes: change } : { revision, change };
  return { path: `/api/plant-profiles/${encodeURIComponent(profileId)}/changes`, body };
}

/**
 * The typed changes a proposal carries, as a list.
 * @param {object} proposal `profile_proposal` event with `change` or `changes`.
 * @returns {object[]} One entry for a single-change card, several for a batch card.
 */
export function proposalChanges(proposal) {
  if (Array.isArray(proposal.changes)) return proposal.changes;
  return proposal.change ? [proposal.change] : [];
}

/**
 * "action target" text for one change, used in history notes.
 * @param {object} change Typed ProfileChange.
 * @returns {string} For example "add_constraint TANK_500" or "update_settings settings".
 */
function changeTarget(change) {
  return `${change.action} ${change.constraint?.constraint_id || change.constraint_id || "settings"}`;
}

/** Format compact cross-dataset feasibility pre-check lines for a proposal card. */
function feasibilityLines(summary) {
  if (!summary) return [];
  const lines = [];
  if (summary.summary) lines.push(`Feasibility check: ${summary.summary}`);
  for (const item of summary.datasets || []) {
    const tag = item.is_selected ? " (selected)" : "";
    const metrics = [
      item.min_achievable_peak_pct != null && `min peak ${item.min_achievable_peak_pct}%`,
      item.min_achievable_spread_pct != null && `min spread ${item.min_achievable_spread_pct} pp`,
    ].filter(Boolean).join(", ");
    lines.push(`• ${item.dataset_name || item.dataset_id}${tag}: ${item.status}${metrics ? ` (${metrics})` : ""}`);
  }
  return lines;
}

/**
 * Summarize a proposal card's content without touching the DOM.
 * @param {object} proposal `profile_proposal` event from the chat stream.
 * @returns {{heading: string, lines: string[], details: object}} Card text and typed evidence.
 */
export function describeProposal(proposal) {
  const changes = proposalChanges(proposal);
  if (changes.length > 1) {
    // Batch card: one block of lines per change, numbered so the planner can
    // match them to the rules they asked for.
    const lines = [];
    changes.forEach((change, index) => {
      const part = describeProposal({ ...proposal, changes: undefined, change, matrix_summary: undefined, feasibility_summary: undefined });
      lines.push(`${index + 1}. ${ACTION_LABELS[change.action] || "Profile change"}: ${part.lines[0] || ""}`, ...part.lines.slice(1));
    });
    lines.push(...feasibilityLines(proposal.feasibility_summary));
    return {
      heading: `${changes.length} changes, saved together · ${proposal.profile_name} (revision ${proposal.profile_revision})`,
      lines,
      details: changes,
    };
  }
  const change = changes[0] || {};
  const lines = [];
  if (change.constraint) {
    const rule = ruleSummary(change.constraint);
    lines.push(rule.title, rule.meta);
    if (rule.source) lines.push(`Planner wording: ${rule.source}`);
  }
  if (change.constraint_id) lines.push(`Constraint: ${change.constraint_id}`);
  for (const [key, value] of Object.entries(change.settings || {})) {
    if (key === "matrix_mode") lines.push(`Compatibility mode: ${matrixModeLabel(value)}`);
    else if (key === "volume_matching") lines.push(`Volume matching: ${volumeMatchingLabel(value)}`);
    else if (key === "pv_mode") lines.push(`Production version: ${pvModeLabel(value)}`);
    else if (key === "coverage_basis") lines.push(`Coverage basis: ${coverageBasisLabel(value)}`);
    else if (key === "sap_settings") lines.push(...describeSapPatch(value));
    // Nested sections (runner_thresholds, cycle_stock_policy) are merged key by key on the server.
    else if (value && typeof value === "object") for (const [field, item] of Object.entries(value)) lines.push(`${key}.${field}: ${item}`);
    else lines.push(`${key}: ${value}`);
  }
  if (change.matrix_rows) {
    const volumes = new Set(change.matrix_rows.map((row) => row.volume_a)).size;
    lines.push(`Replace volume compatibility: ${volumes} volumes, ${change.matrix_rows.length} pairs`);
    const summary = proposal.matrix_summary;
    if (summary) {
      if (summary.added_volumes.length) lines.push(`Added volumes (L): ${summary.added_volumes.join(", ")}`);
      if (summary.removed_volumes.length) lines.push(`Removed volumes (L): ${summary.removed_volumes.join(", ")}`);
      const statuses = Object.entries(summary.pairs_by_status).map(([status, count]) => `${status} ${count}`).join(", ");
      lines.push(`Volume pairs by status: ${statuses}`);
      lines.push(`Existing pairs changed: ${summary.changed_pair_count}`);
      // Class matrices: which dataset products change class with the new stops.
      for (const item of summary.reclassified_volumes || []) {
        lines.push(`${item.volume} L (${item.product_count} product${item.product_count === 1 ? "" : "s"}): class ${item.from ?? "none"} → ${item.to ?? "none"}`);
      }
      if (summary.unclassified_volumes?.length) lines.push(`Volumes without a class (a run would stop): ${summary.unclassified_volumes.join(", ")} L`);
    }
  }
  lines.push(...feasibilityLines(proposal.feasibility_summary));
  return {
    heading: `${ACTION_LABELS[change.action] || "Profile change"} · ${proposal.profile_name} (revision ${proposal.profile_revision})`,
    lines,
    details: change,
  };
}

/**
 * Text added to the page conversation so the next assistant turn knows the decision.
 * @param {object} proposal Proposal the user decided on.
 * @param {boolean} approved Whether it was approved.
 * @param {number} [revision] Saved profile revision after approval.
 * @returns {string} History note.
 */
export function decisionNote(proposal, approved, revision) {
  const targets = proposalChanges(proposal).map(changeTarget).join(", ");
  return approved
    ? `[Approved in UI] ${targets} on profile ${proposal.profile_id}; saved as revision ${revision}.`
    : `[Rejected in UI] ${targets} on profile ${proposal.profile_id}; nothing was saved.`;
}

/**
 * Render an approval card. Buttons disable after a decision; errors stay on the card.
 * @param {object} proposal `profile_proposal` event.
 * @param {{approve: Function, reject: Function}} handlers Async approve returns the saved profile.
 * @returns {HTMLElement} Card element.
 */
export function renderProposalCard(proposal, handlers) {
  const { heading, lines, details } = describeProposal(proposal);
  const card = el("div", null, "chat-message proposal-card");
  const summary = el("p", proposal.summary);
  const list = el("ul");
  for (const line of lines) list.append(el("li", line));
  const evidence = el("details");
  evidence.append(el("summary", "Typed change"), el("pre", JSON.stringify(details, null, 2), "evidence"));
  const status = el("p", "Not saved. Review, then Approve or Reject.", "muted");
  status.setAttribute("role", "status");
  const approve = el("button", "Approve", "proposal-approve");
  const reject = el("button", "Reject", "proposal-reject");
  approve.type = reject.type = "button";
  const actions = el("div", null, "actions");
  actions.append(approve, reject);
  card.append(el("strong", heading), summary, list, evidence, status, actions);

  /** Apply one decision; after a failed save the card stays open for another attempt. */
  async function decide(approved) {
    approve.disabled = reject.disabled = true;
    try {
      if (approved) {
        const saved = await handlers.approve(proposal);
        // A card that only adds rules may be applied on top of a newer revision.
        const rebased = saved.applied_on_revision != null && saved.applied_on_revision !== proposal.profile_revision;
        status.textContent = `Approved and saved as profile revision ${saved.revision}.`
          + (rebased ? ` Added on top of revision ${saved.applied_on_revision}, which already had other approved changes.` : "");
      } else {
        await handlers.reject(proposal);
        status.textContent = "Rejected. Nothing was saved.";
      }
      card.classList.add(approved ? "approved" : "rejected");
    } catch (error) {
      // A stale revision can never succeed; other failures (network, validation) may be retried.
      const stale = /revision/i.test(error.message);
      status.textContent = stale
        ? "The profile changed after this proposal. Ask the Assistant to propose it again."
        : `Could not save: ${error.message}`;
      approve.disabled = stale;
      reject.disabled = false;
    }
  }
  approve.addEventListener("click", () => decide(true));
  reject.addEventListener("click", () => decide(false));
  return card;
}
