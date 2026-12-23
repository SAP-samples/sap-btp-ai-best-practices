/**
 * Open or download a shipment document fetched from the API.
 *
 * A blob URL runs in the application's own origin, so a stored HTML or SVG
 * file opened in a new tab could execute scripts with the user's session
 * (finding F22-04866). Only PDF, PNG and JPEG blobs are opened in a new tab;
 * every other type is re-wrapped as `application/octet-stream` and downloaded.
 */

/** MIME types that are safe to display inline. Keep in sync with the API. */
export const INLINE_PREVIEW_TYPES = Object.freeze(["application/pdf", "image/png", "image/jpeg"]);

/**
 * Decide how a document blob is shown.
 *
 * @param {string} type MIME type of the blob.
 * @returns {"open" | "download"} Inline preview for allowlisted types, download otherwise.
 */
export function previewMode(type) {
  const normalized = String(type || "").split(";")[0].trim().toLowerCase();
  return INLINE_PREVIEW_TYPES.includes(normalized) ? "open" : "download";
}

/**
 * Show a document blob: open allowlisted types, download everything else.
 *
 * @param {Blob} blob Document content returned by the API.
 * @param {string} [fileName] Suggested download name.
 */
export function openDocumentBlob(blob, fileName = "document") {
  if (previewMode(blob.type) === "open") {
    const url = URL.createObjectURL(blob);
    window.open(url, "_blank", "noopener");
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    return;
  }
  const safeBlob = new Blob([blob], { type: "application/octet-stream" });
  const url = URL.createObjectURL(safeBlob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName || "document";
  anchor.rel = "noopener";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
