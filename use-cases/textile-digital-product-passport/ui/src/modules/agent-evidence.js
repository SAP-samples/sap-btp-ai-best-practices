/**
 * Format grounded KG agent evidence, warnings, and per-step execution trace.
 */

export function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function formatStepItem(step) {
  const tool = escapeHtml(step?.tool || "unknown_tool");
  const status = escapeHtml(step?.status || "unknown");
  const purpose = step?.purpose ? ` — ${escapeHtml(step.purpose)}` : "";
  const error =
    step?.status && step.status !== "success" && step?.error
      ? `: ${escapeHtml(step.error)}`
      : "";
  return `<li><code>${tool}</code> (${status})${purpose}${error}</li>`;
}

export function buildEvidencePanelHtml(result) {
  const parts = [];
  if (result?.sparql) {
    parts.push(`<strong>SPARQL</strong><pre>${escapeHtml(result.sparql)}</pre>`);
  }
  if (Array.isArray(result?.sources) && result.sources.length) {
    parts.push(
      `<strong>Sources</strong><ul>${result.sources
        .map((s) => `<li>${escapeHtml(JSON.stringify(s))}</li>`)
        .join("")}</ul>`
    );
  }
  if (Array.isArray(result?.warnings) && result.warnings.length) {
    parts.push(
      `<strong>Warnings</strong><ul>${result.warnings
        .map((w) => `<li>${escapeHtml(String(w))}</li>`)
        .join("")}</ul>`
    );
  }
  if (Array.isArray(result?.steps) && result.steps.length) {
    parts.push(
      `<strong>Steps</strong><ul>${result.steps.map(formatStepItem).join("")}</ul>`
    );
  }
  if (!parts.length) return "";
  return `<ui5-panel header-text="Evidence" collapsed>${parts.join("")}</ui5-panel>`;
}
