/**
 * DPP cockpit API: named wrappers over the FastAPI /api/v1 surface.
 *
 * Every call goes through src/services/api-client.js, which handles sign-in
 * (no credential in the browser: the SAP Application Router adds the user's
 * JWT), CSRF tokens on writes, public-showcase tickets and 401 session-expiry
 * notifications. See docs/user-authentication.md and docs/public-access.md.
 */

import {
  API_BASE_URL,
  csrfFetch,
  request,
  requestFormData,
  streamNDJSON
} from "./api-client.js";

export { API_BASE_URL, request, streamNDJSON };

/**
 * Multipart POST (file upload). The browser sets the multipart boundary
 * itself, so no Content-Type header is forced.
 *
 * @param {string} endpoint API endpoint path.
 * @param {FormData} formData Multipart payload.
 * @param {object} [headers] Extra request headers.
 * @returns {Promise<object>} Parsed JSON response.
 */
export function postMultipart(endpoint, formData, headers = {}) {
  return requestFormData(endpoint, "POST", formData, headers);
}

/**
 * Fetch an attachment and save it under the server-provided filename.
 *
 * @param {string} endpoint API endpoint path returning an attachment.
 * @param {string} fallbackName Filename used when the response names none.
 * @returns {Promise<void>}
 * @throws {Error} With `status` for non-2xx responses.
 */
async function saveAttachment(endpoint, fallbackName) {
  const response = await csrfFetch(`${API_BASE_URL}${endpoint}`, { method: "GET" });
  if (!response.ok) {
    const error = new Error(`Download failed with HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  const disposition = response.headers.get("Content-Disposition") || "";
  const filename = disposition.match(/filename="?([^";]+)"?/i)?.[1] || fallbackName;
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

// Build a query string from an object, skipping null/undefined/empty values.
function query(params = {}) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== "") {
      search.set(key, value);
    }
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

/* ------------------------------------------------------------------ */
/* DPP cockpit API — named wrappers over the FastAPI /api/v1 surface. */
/* ------------------------------------------------------------------ */

// Portfolio & readiness
export const listProducts = (params = {}) =>
  request(`/api/v1/products${query(params)}`);
export const getPortfolioReadiness = (params = {}) =>
  request(`/api/v1/portfolio/readiness${query(params)}`);
export const getReadiness = (modelId, { view, variantId } = {}) =>
  request(
    `/api/v1/dpp/${encodeURIComponent(modelId)}/readiness${query({ view, variant_id: variantId })}`
  );
export const getReadinessComparison = (modelId, { variantId } = {}) =>
  request(
    `/api/v1/dpp/${encodeURIComponent(modelId)}/readiness-comparison${query({ variant_id: variantId })}`
  );

// DPP projection & export
export const getDpp = (modelId, { view, variantId, asOf } = {}) =>
  request(
    `/api/v1/dpp/${encodeURIComponent(modelId)}${query({ view, variant_id: variantId, as_of: asOf })}`
  );
export const resolveProduct = (identifier) =>
  request(`/api/v1/products/resolve${query({ identifier })}`);
export const exportDpp = (modelId, { view, variantId, envelope, includeMissing } = {}) =>
  request(
    `/api/v1/dpp/${encodeURIComponent(modelId)}/export${query({
      view,
      variant_id: variantId,
      envelope,
      include_missing: includeMissing
    })}`
  );
/**
 * Download a DPP JSON attachment.
 *
 * Fetched (not navigated) so the call goes through the API client like every
 * other request, keeping the server-provided filename.
 *
 * @param {string} modelId Product model identifier.
 * @param {{view?:string, variantId?:string, envelope?:boolean, includeMissing?:boolean}} options
 * @returns {Promise<void>}
 */
export function downloadDpp(
  modelId,
  { view, variantId, envelope, includeMissing } = {}
) {
  const endpoint = `/api/v1/dpp/${encodeURIComponent(modelId)}/export${query({
    view,
    variant_id: variantId,
    envelope,
    include_missing: includeMissing,
    download: true
  })}`;
  return saveAttachment(endpoint, `dpp-${modelId}.json`);
}

// Batch DPP export (start job -> poll -> download zip)
export const startBatchExport = (body) =>
  request("/api/v1/dpp/export-batch", "POST", body);
export const getBatchExportJob = (jobId) =>
  request(`/api/v1/dpp/export-batch/${encodeURIComponent(jobId)}`);
/**
 * Download a completed batch-export zip, keeping the server-provided filename.
 *
 * @param {string} jobId Batch-export job identifier.
 * @returns {Promise<void>}
 */
export function downloadBatchExport(jobId) {
  return saveAttachment(
    `/api/v1/dpp/export-batch/${encodeURIComponent(jobId)}/download`,
    `dpp-export-${jobId}.zip`
  );
}

// Quality ingest (draft -> review -> confirm)
export function uploadQualityReport(file) {
  const form = new FormData();
  form.append("file", file);
  return postMultipart("/api/v1/quality-reports", form);
}
export const getQualityJob = (jobId) =>
  request(`/api/v1/quality-reports/${encodeURIComponent(jobId)}`);
export const getQualityDraft = (jobId) =>
  request(`/api/v1/quality-reports/${encodeURIComponent(jobId)}/draft`);
export const patchQualityDraft = (jobId, body) =>
  request(`/api/v1/quality-reports/${encodeURIComponent(jobId)}`, "PATCH", body);
export const confirmQualityJob = (jobId) =>
  request(`/api/v1/quality-reports/${encodeURIComponent(jobId)}/confirm`, "POST");
export const rejectQualityJob = (jobId) =>
  request(`/api/v1/quality-reports/${encodeURIComponent(jobId)}/reject`, "POST");

// Per-field authoritative-source policy (settings page)
export const getFieldAuthority = () =>
  request("/api/v1/settings/field-authority");
/**
 * Persist authoritative-source edits.
 *
 * @param {Object<string,string>} edits field_id -> source ("SAP" | "LABEL").
 * @returns {Promise<{updated:number}>}
 */
export const putFieldAuthority = (edits) =>
  request("/api/v1/settings/field-authority", "PUT", { edits });
/**
 * Persist criticality edits.
 *
 * @param {Object<string,string>} edits field_id -> level ("NONE"|"MODEL"|"VARIANT").
 * @returns {Promise<{updated:number}>}
 */
export const putFieldCriticality = (edits) =>
  request("/api/v1/settings/field-criticality", "PUT", { edits });
/**
 * Persist "empty value is not applicable" edits.
 *
 * @param {Object<string,boolean>} edits field_id -> flag. true reports an empty
 *   value as NOT_APPLICABLE (not a gap); false restores MISSING.
 * @returns {Promise<{updated:number}>}
 */
export const putFieldNotApplicable = (edits) =>
  request("/api/v1/settings/field-not-applicable", "PUT", { edits });

// HANA-backed usage telemetry used by the estimated-cost page
export const usageSummary = (params = {}) =>
  request(`/api/v1/usage/summary${query(params)}`);
export const usageByOperation = (params = {}) =>
  request(`/api/v1/usage/by-operation${query(params)}`);
export const usageByProduct = (params = {}) =>
  request(`/api/v1/usage/by-product${query(params)}`);
export const usageTimeseries = (params = {}) =>
  request(`/api/v1/usage/timeseries${query(params)}`);
/** Permanently clear the HANA-backed token-usage dashboard history. */
export const resetUsage = () => request("/api/v1/usage", "DELETE");

// KG agent (context-aware sidebar chat)
export const invokeAgent = (body) =>
  request("/api/v1/kg-agent/invocations", "POST", body);
/**
 * Delete one of the caller's agent conversation contexts (HTTP 204).
 *
 * @param {string} contextId Conversation UUID.
 * @returns {Promise<null>} Resolves when the context is gone.
 */
export const deleteAgentContext = (contextId) =>
  request(`/api/v1/kg-agent/contexts/${encodeURIComponent(contextId)}`, "DELETE");

/** Return the signed-in user (`GET /api/me`) for the shell bar. */
export const getCurrentUser = () => request("/api/me");
