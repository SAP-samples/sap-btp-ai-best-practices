/**
 * Context-aware KG-agent chat, mounted as a right-hand sidebar on cockpit pages.
 *
 * The agent is read-only and grounded: it answers only from the knowledge
 * graph. This component is deliberately NOT a page — pages call
 * mountAgentChat(container, {getSubject}) to embed it. It passes the page's
 * current product as `subject` on every turn, keeps one conversation
 * `context_id` per mount, and tears itself down on the router's `pageChanged`
 * event so a navigation never leaves a stale listener behind.
 *
 * No streaming: the agent endpoint is request/response, so we show a spinner
 * and render the final answer (markdown) plus a collapsible evidence panel
 * (SPARQL, sources, per-step trace).
 */
import { marked } from "marked";
import { invokeAgent, deleteAgentContext } from "../services/api.js";

// UI5 components used by the chat panel.
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/TextArea.js";
import "@ui5/webcomponents/dist/BusyIndicator.js";
import "@ui5/webcomponents/dist/Panel.js";
import "@ui5/webcomponents/dist/Title.js";

/**
 * Mount the chat into a container.
 * @param {HTMLElement} container - host element (cleared and owned by the chat)
 * @param {{getSubject?: () => ({type:string,id:string}|null), evidenceView?:string}} options
 * @returns {{destroy: () => void}}
 */
export function mountAgentChat(container, { getSubject = () => null, evidenceView = "current" } = {}) {
  if (!container) return { destroy() {} };

  let contextId = null;
  let busy = false;

  container.innerHTML = `
    <div class="agent-chat">
      <div class="agent-chat__header">
        <ui5-title level="H5">DPP Assistant</ui5-title>
        <ui5-text class="agent-chat__subject"></ui5-text>
      </div>
      <div class="agent-chat__log" aria-live="polite"></div>
      <div class="agent-chat__composer">
        <ui5-textarea class="agent-chat__input" placeholder="Ask about this product's DPP…" rows="2"></ui5-textarea>
        <ui5-button class="agent-chat__send" design="Emphasized" icon="paper-plane" tooltip="Ask"></ui5-button>
      </div>
    </div>
  `;

  const log = container.querySelector(".agent-chat__log");
  const input = container.querySelector(".agent-chat__input");
  const send = container.querySelector(".agent-chat__send");
  const subjectLabel = container.querySelector(".agent-chat__subject");

  function refreshSubjectLabel() {
    const subject = getSubject();
    subjectLabel.textContent = subject
      ? `Scope: ${subject.type} ${subject.id}`
      : "Scope: whole portfolio";
  }
  refreshSubjectLabel();

  function appendBubble(role, contentHtml) {
    const bubble = document.createElement("div");
    bubble.className = `agent-chat__bubble agent-chat__bubble--${role}`;
    bubble.innerHTML = contentHtml;
    log.appendChild(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  function evidencePanel(result) {
    const parts = [];
    if (result.sparql) {
      parts.push(`<strong>SPARQL</strong><pre>${escapeHtml(result.sparql)}</pre>`);
    }
    if (Array.isArray(result.sources) && result.sources.length) {
      parts.push(
        `<strong>Sources</strong><ul>${result.sources
          .map((s) => `<li>${escapeHtml(JSON.stringify(s))}</li>`)
          .join("")}</ul>`
      );
    }
    if (Array.isArray(result.warnings) && result.warnings.length) {
      parts.push(
        `<strong>Warnings</strong><ul>${result.warnings
          .map((w) => `<li>${escapeHtml(String(w))}</li>`)
          .join("")}</ul>`
      );
    }
    if (!parts.length) return "";
    return `<ui5-panel header-text="Evidence" collapsed>${parts.join("")}</ui5-panel>`;
  }

  async function ask() {
    const message = (input.value || "").trim();
    if (!message || busy) return;
    busy = true;
    send.loading = true;
    input.value = "";
    refreshSubjectLabel();
    appendBubble("user", escapeHtml(message));
    const thinking = appendBubble("agent", '<ui5-busy-indicator active size="S"></ui5-busy-indicator>');

    const subject = getSubject();
    const body = { message, evidence_view: evidenceView };
    if (contextId) body.context_id = contextId;
    if (subject) body.subject = subject;

    try {
      const result = await invokeAgent(body);
      contextId = result.context_id || contextId;
      const answerHtml = marked.parse(result.answer || "_No grounded answer._");
      thinking.innerHTML = answerHtml + evidencePanel(result);
    } catch (error) {
      thinking.innerHTML = `<span class="agent-chat__error">Error: ${escapeHtml(error.message)}</span>`;
    } finally {
      busy = false;
      send.loading = false;
      log.scrollTop = log.scrollHeight;
    }
  }

  send.addEventListener("click", ask);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      ask();
    }
  });

  // Tear down when the router swaps pages: drop the server-side context and
  // stop listening. The router also fires `pageChanged` for the page that just
  // mounted this chat (right after page init), so ignore events while our
  // container is still in the document. A real navigation replaces the page
  // HTML, which detaches the container.
  function onPageChanged() {
    if (container.isConnected) return;
    destroy();
  }
  window.addEventListener("pageChanged", onPageChanged);

  function destroy() {
    window.removeEventListener("pageChanged", onPageChanged);
    if (contextId) {
      // Best-effort cleanup; ignore failures. There is no server-side expiry:
      // contexts left by a tab close or reload stay in DPP_KG_AGENT_MEMORY.
      deleteAgentContext(contextId).catch(() => {});
      contextId = null;
    }
  }

  return { destroy, refreshSubjectLabel };
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
