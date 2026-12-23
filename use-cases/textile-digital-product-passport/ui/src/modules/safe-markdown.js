/**
 * Safe rendering of assistant (LLM) answers written in Markdown.
 *
 * The assistant's answer is model output: a prompt injected through imported
 * data or a quality report can make it contain HTML. `marked` passes HTML
 * through unchanged, so the parsed answer is sanitized with DOMPurify before
 * it reaches `innerHTML`:
 *
 * - scripts, event handlers and `javascript:` URLs are removed (DOMPurify
 *   defaults);
 * - images, media, SVG, MathML, forms, frames and inline styles are removed,
 *   so an answer cannot load a remote resource without a click (zero-click
 *   data exfiltration through an image URL);
 * - links may only use `http:`, `https:` or `mailto:` and always open in a
 *   new tab with `rel="noopener noreferrer"` (no access to this window, no
 *   referrer leak).
 *
 * Usage:
 *   import DOMPurify from "dompurify";
 *   const renderAnswer = createAnswerRenderer(DOMPurify);
 *   element.innerHTML = renderAnswer(result.answer);
 */

import { marked } from "marked";

/** Tags removed from assistant answers in addition to DOMPurify's defaults. */
export const FORBIDDEN_TAGS = Object.freeze([
  "img",
  "picture",
  "source",
  "video",
  "audio",
  "track",
  "svg",
  "math",
  "style",
  "form",
  "input",
  "button",
  "textarea",
  "select",
  "iframe",
  "object",
  "embed",
  "link",
  "meta",
  "base",
]);

/** Attributes removed from assistant answers in addition to DOMPurify's defaults. */
export const FORBIDDEN_ATTRIBUTES = Object.freeze(["style", "srcset", "background", "poster"]);

/** Link targets allowed in assistant answers. */
export const SAFE_LINK = /^(?:https?:|mailto:)/i;

const CONFIG = Object.freeze({
  FORBID_TAGS: [...FORBIDDEN_TAGS],
  FORBID_ATTR: [...FORBIDDEN_ATTRIBUTES],
  ALLOW_DATA_ATTR: false,
  ALLOWED_URI_REGEXP: SAFE_LINK,
});

const configuredInstances = new WeakSet();

/**
 * Add the link hook to a DOMPurify instance once.
 *
 * @param {object} purify DOMPurify instance (browser default export, or one
 *   created with `createDOMPurify(window)` in tests).
 */
function addLinkHook(purify) {
  if (configuredInstances.has(purify)) return;
  purify.addHook("afterSanitizeAttributes", (node) => {
    if (node.tagName !== "A") return;
    const href = node.getAttribute("href") || "";
    if (!SAFE_LINK.test(href)) {
      node.removeAttribute("href");
      return;
    }
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noopener noreferrer");
  });
  configuredInstances.add(purify);
}

/**
 * Build the function that turns an assistant answer into safe HTML.
 *
 * @param {object} purify DOMPurify instance used for sanitizing.
 * @returns {(markdown: string) => string} Renderer: Markdown in, sanitized
 *   HTML string out (safe to assign to `innerHTML`).
 */
export function createAnswerRenderer(purify) {
  addLinkHook(purify);
  return function renderAnswer(markdown) {
    const html = marked.parse(String(markdown ?? ""));
    return purify.sanitize(html, CONFIG);
  };
}
