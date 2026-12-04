const BUILD_ENV = import.meta.env || {};
export const API_BASE_URL = (BUILD_ENV.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
export const API_KEY = BUILD_ENV.VITE_API_KEY;

// General Request function to the API
export async function request(endpoint, method = "GET", body = null, headers = {}) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": API_KEY,
      ...headers
    },
    body: body ? JSON.stringify(body) : null
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  if (response.status === 204) return null;
  return response.json();
}

// Multipart POST (file upload). Unlike request(), it does NOT set
// Content-Type: the browser sets the multipart boundary itself. The API key
// header is still sent.
export async function postMultipart(endpoint, formData, headers = {}) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method: "POST",
    headers: {
      "X-API-Key": API_KEY,
      ...headers
    },
    body: formData
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  return response.json();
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
 * Download a DPP JSON attachment through an authenticated fetch.
 *
 * Direct navigation cannot send the required X-API-Key header. Fetching the
 * blob first preserves API authentication and the server-provided filename.
 *
 * @param {string} modelId Product model identifier.
 * @param {{view?:string, variantId?:string, envelope?:boolean, includeMissing?:boolean}} options
 * @returns {Promise<void>}
 */
export async function downloadDpp(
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
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    headers: { "X-API-Key": API_KEY }
  });
  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  const disposition = response.headers.get("Content-Disposition") || "";
  const filename = disposition.match(/filename="?([^";]+)"?/i)?.[1] ||
    `dpp-${modelId}.json`;
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

// Batch DPP export (start job -> poll -> download zip)
export const startBatchExport = (body) =>
  request("/api/v1/dpp/export-batch", "POST", body);
export const getBatchExportJob = (jobId) =>
  request(`/api/v1/dpp/export-batch/${encodeURIComponent(jobId)}`);
/**
 * Download a completed batch-export zip through an authenticated fetch.
 *
 * Mirrors downloadDpp(): fetches the blob with the X-API-Key header (direct
 * navigation cannot send it) and preserves the server-provided filename.
 *
 * @param {string} jobId Batch-export job identifier.
 * @returns {Promise<void>}
 */
export async function downloadBatchExport(jobId) {
  const endpoint = `/api/v1/dpp/export-batch/${encodeURIComponent(jobId)}/download`;
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    headers: { "X-API-Key": API_KEY }
  });
  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }
  const disposition = response.headers.get("Content-Disposition") || "";
  const filename = disposition.match(/filename="?([^";]+)"?/i)?.[1] ||
    `dpp-export-${jobId}.zip`;
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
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
// DELETE returns 204 (no body), so bypass request()'s JSON parse.
export const deleteAgentContext = (contextId) =>
  fetch(`${API_BASE_URL}/api/v1/kg-agent/contexts/${encodeURIComponent(contextId)}`, {
    method: "DELETE",
    headers: { "X-API-Key": API_KEY }
  });

export async function streamNDJSON(endpoint, { method = "POST", body = null, headers = {}, onChunk } = {}) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": API_KEY,
      ...headers
    },
    body: body ? JSON.stringify(body) : null
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  const reader = response.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const obj = JSON.parse(trimmed);
        if (onChunk) onChunk(obj);
      } catch (e) {
        console.error("Failed to parse NDJSON line:", line, e);
      }
    }
  }

  if (buffer.trim()) {
    try {
      const obj = JSON.parse(buffer.trim());
      if (onChunk) onChunk(obj);
    } catch (e) {
      // ignore trailing partial
    }
  }
}
