/**
 * Markdown rendering for agent (LLM) output.
 *
 * Agent answers can contain any text, including content injected through a
 * prompt or through data the agent read. They are converted with `marked`
 * and then sanitized with DOMPurify, so scripts, event-handler attributes,
 * javascript: URLs and other active content never reach the page
 * (finding F22-02415).
 *
 * Usage:
 *   import { renderMarkdown } from "../../utils/markdown.js";
 *   element.innerHTML = renderMarkdown(agentText);
 */

import { marked } from "marked";
import DOMPurify from "dompurify";

/**
 * Convert agent Markdown to sanitized HTML.
 *
 * @param {string} markdown Markdown text returned by the agent.
 * @returns {string} HTML that is safe to assign to innerHTML.
 */
export function renderMarkdown(markdown) {
  return DOMPurify.sanitize(marked.parse(String(markdown ?? "")));
}
