/* Chatbot UI5 Components */
import "@ui5/webcomponents-fiori/dist/Page.js";
import "@ui5/webcomponents/dist/Bar.js";
import "@ui5/webcomponents/dist/Card.js";
import "@ui5/webcomponents/dist/CardHeader.js";
import "@ui5/webcomponents/dist/List.js";
import "@ui5/webcomponents/dist/ListItemStandard.js";
import "@ui5/webcomponents/dist/TextArea.js";
import "@ui5/webcomponents/dist/Label.js";
import "@ui5/webcomponents/dist/BusyIndicator.js";
import "@ui5/webcomponents/dist/Dialog.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/CheckBox.js";
import "@ui5/webcomponents/dist/Title.js";
import "@ui5/webcomponents/dist/Link.js";

/* Icons */
import "@ui5/webcomponents-icons/dist/da.js";
import "@ui5/webcomponents-icons/dist/paper-plane.js";
import "@ui5/webcomponents-icons/dist/chart-table-view.js";
import "@ui5/webcomponents-icons/dist/trend-up.js";
import "@ui5/webcomponents-icons/dist/business-objects-experience.js";
import "@ui5/webcomponents-icons/dist/compare.js";
import "@ui5/webcomponents-icons/dist/employee.js";
import "@ui5/webcomponents-icons/dist/pdf-attachment.js";
import "@ui5/webcomponents-icons/dist/excel-attachment.js";
import "@ui5/webcomponents-icons/dist/doc-attachment.js";
import "@ui5/webcomponents-icons/dist/download.js";

/* API */
import { request, requestBlob } from "../../services/api.js";

/* Markdown parsing */
import { renderMarkdown } from "../../utils/markdown.js";
import { escapeHtml } from "../../utils/html.js";

// Session state - persisted across messages
let sessionId = null;

export default function initChatbotPage() {
  console.log("Chatbot page initialized");

  const chatInput = document.getElementById("chat-input");
  const sendBtn = document.getElementById("send-btn");
  const chatMessages = document.getElementById("chat-messages");
  const suggestionsList = document.getElementById("suggestions-list");
  const busyIndicator = document.getElementById("chat-busy");
  const disclaimerDialog = document.getElementById("ai-disclaimer-dialog");
  const disclaimerOptOut = document.getElementById("ai-disclaimer-optout");
  const disclaimerOk = document.getElementById("ai-disclaimer-ok");
  const disclaimerCancel = document.getElementById("ai-disclaimer-cancel");
  const disclaimerKey = "ai_disclaimer_acknowledged";

  // Send message on button click
  sendBtn.addEventListener("click", () => {
    sendMessage();
  });

  // Send message on Enter (without Shift)
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // Handle suggestion clicks
  suggestionsList.addEventListener("item-click", (e) => {
    const question = e.detail.item.getAttribute("data-question");
    if (question) {
      chatInput.value = question;
      sendMessage();
    }
  });

  // Show disclaimer dialog unless user opted out previously
  function maybeShowDisclaimer() {
    if (!disclaimerDialog) return;
    const acknowledged = localStorage.getItem(disclaimerKey) === "true";
    if (!acknowledged) {
      disclaimerDialog.open = true;
    }
  }

  function closeDisclaimer(acknowledge) {
    if (!disclaimerDialog) return;
    if (acknowledge && disclaimerOptOut && disclaimerOptOut.checked) {
      localStorage.setItem(disclaimerKey, "true");
    }
    disclaimerDialog.open = false;
  }

  if (disclaimerOk) {
    disclaimerOk.addEventListener("click", () => closeDisclaimer(true));
  }

  if (disclaimerCancel) {
    disclaimerCancel.addEventListener("click", () => closeDisclaimer(false));
  }

  maybeShowDisclaimer();

  async function sendMessage() {
    const message = chatInput.value.trim();
    if (!message) return;

    // Add user message
    addMessage(message, "user");

    // Clear input
    chatInput.value = "";

    // Disable input while processing
    chatInput.disabled = true;
    sendBtn.disabled = true;

    // Show busy indicator
    busyIndicator.active = true;

    try {
      // Call the chatbot API
      const response = await request("/api/chatbot/chat", "POST", {
        message: message,
        session_id: sessionId,
      });

      // Store session ID for continuity
      sessionId = response.session_id;

      // Add assistant response with attachments
      addMessage(response.message, "assistant", response.attachments || []);

      // Log tool calls if any (for debugging)
      if (response.tool_calls && response.tool_calls.length > 0) {
        console.log("Agent used tools:", response.tool_calls.map(t => t.name).join(", "));
      }
      if (response.attachments && response.attachments.length > 0) {
        console.log("Attachments:", response.attachments.map(a => a.filename).join(", "));
      }
    } catch (error) {
      console.error("Chatbot API error:", error);
      addMessage(
        `I apologize, but I encountered an error: ${error.message}. Please try again.`,
        "assistant"
      );
    } finally {
      // Hide busy indicator
      busyIndicator.active = false;

      // Re-enable input
      chatInput.disabled = false;
      sendBtn.disabled = false;
      chatInput.focus();
    }
  }

  function addMessage(text, role, attachments = []) {
    const stickToBottom = isNearBottom();
    const messageDiv = document.createElement("div");
    messageDiv.className = `message ${role}`;

    const avatarDiv = document.createElement("div");
    avatarDiv.className = "message-avatar";

    const icon = document.createElement("ui5-icon");
    icon.setAttribute("name", role === "assistant" ? "da" : "employee");
    avatarDiv.appendChild(icon);

    const contentDiv = document.createElement("div");
    contentDiv.className = "message-content";

    const textEl = document.createElement("div");
    textEl.className = "message-text";
    // Parse markdown to HTML (supports tables, bold, lists, etc.). The text comes
    // from the LLM agent (and can echo prompt-injected content), so the HTML is
    // sanitized before insertion: no scripts, event handlers or javascript: URLs
    // (finding F22-02415).
    textEl.innerHTML = renderMarkdown(text);
    contentDiv.appendChild(textEl);

    // Render attachments if present
    if (attachments && attachments.length > 0) {
      const attachmentsDiv = document.createElement("div");
      attachmentsDiv.className = "message-attachments";

      for (const attachment of attachments) {
        // Files are fetched through the API client (session cookie / CSRF in
        // the private build, single-use ticket in the public build) and shown
        // through a local object URL; a plain <img src> or <a href> request
        // could not authenticate in the public build.
        const fileEndpoint = `/api/chatbot/files/${encodeURIComponent(attachment.filename)}`;

        if (attachment.file_type === "image") {
          // Image: display inline with click-to-enlarge
          const img = document.createElement("img");
          img.alt = attachment.filename;
          img.className = "attachment-image";
          attachmentsDiv.appendChild(img);
          requestBlob(fileEndpoint)
            .then((blob) => {
              const objectUrl = URL.createObjectURL(blob);
              img.src = objectUrl;
              img.addEventListener("click", () => openLightbox(objectUrl));
            })
            .catch((error) => {
              console.error("Could not load image attachment:", error);
              img.alt = `${attachment.filename} (could not be loaded)`;
            });
        } else {
          // CSV/PDF/DOCX: download button (fetched on click)
          const downloadLink = document.createElement("a");
          downloadLink.href = "#";
          downloadLink.className = "attachment-download";
          downloadLink.addEventListener("click", (event) => {
            event.preventDefault();
            downloadAttachment(fileEndpoint, attachment.filename);
          });

          const downloadIcon = document.createElement("ui5-icon");
          const iconName =
            attachment.file_type === "pdf"
              ? "pdf-attachment"
              : attachment.file_type === "docx"
                ? "doc-attachment"
                : "excel-attachment";
          downloadIcon.setAttribute("name", iconName);
          downloadLink.appendChild(downloadIcon);

          const label = document.createElement("span");
          label.textContent = attachment.filename;
          downloadLink.appendChild(label);

          attachmentsDiv.appendChild(downloadLink);
        }
      }

      contentDiv.appendChild(attachmentsDiv);
    }

    messageDiv.appendChild(avatarDiv);
    messageDiv.appendChild(contentDiv);

    chatMessages.appendChild(messageDiv);
    if (stickToBottom) {
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }
  }

  /**
   * Download one agent-generated file through the API client.
   *
   * @param {string} endpoint API path of the file.
   * @param {string} filename Name offered to the browser's save dialog.
   * @returns {Promise<void>} Resolves once the download has been started.
   */
  async function downloadAttachment(endpoint, filename) {
    try {
      const blob = await requestBlob(endpoint);
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      // Give the browser time to start the download before releasing the URL.
      setTimeout(() => URL.revokeObjectURL(objectUrl), 60_000);
    } catch (error) {
      console.error("Attachment download failed:", error);
      addMessage(`The file ${filename} could not be downloaded (${error.message}).`, "assistant");
    }
  }

  // Only auto-scroll when the user is already at (or near) the bottom
  function isNearBottom() {
    const distanceFromBottom = chatMessages.scrollHeight - chatMessages.scrollTop - chatMessages.clientHeight;
    return distanceFromBottom < 32;
  }

  // Lightbox functionality for image attachments
  const lightbox = document.getElementById("image-lightbox");
  const lightboxImage = document.getElementById("lightbox-image");
  const lightboxClose = document.getElementById("lightbox-close");

  function openLightbox(imgSrc) {
    lightboxImage.src = imgSrc;
    lightbox.classList.add("active");
  }

  function closeLightbox() {
    lightbox.classList.remove("active");
    lightboxImage.src = "";
  }

  // Close lightbox on backdrop click
  lightbox.addEventListener("click", closeLightbox);

  // Close lightbox on close button click
  lightboxClose.addEventListener("click", (e) => {
    e.stopPropagation();
    closeLightbox();
  });

  // Prevent closing when clicking the image itself
  lightboxImage.addEventListener("click", (e) => e.stopPropagation());

  // Close lightbox on Escape key
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && lightbox.classList.contains("active")) {
      closeLightbox();
    }
  });

  // Helper function to show scenario context indicator
  function showScenarioContextIndicator(scenario) {
    const contextDiv = document.createElement("div");
    contextDiv.className = "scenario-context-indicator";
    contextDiv.innerHTML = `
      <div class="context-header">
        <ui5-icon name="simulate"></ui5-icon>
        <span>Analyzing Scenario: <strong>${escapeHtml(scenario.scenario_name)}</strong></span>
      </div>
      <div class="context-details">
        <span>Channel: ${escapeHtml(scenario.channel)}</span>
        <span>Horizon: Week ${escapeHtml(scenario.time_window.horizon_start)}-${escapeHtml(scenario.time_window.horizon_end)}</span>
        <span>Modifications: ${escapeHtml(scenario.modifications.length)}</span>
      </div>
    `;
    // Insert before chat messages
    chatMessages.parentNode.insertBefore(contextDiv, chatMessages);
  }

  // Check for pending scenario analysis from Scenario Maker
  const pendingScenarioData = sessionStorage.getItem("pendingScenarioAnalysis");
  if (pendingScenarioData) {
    try {
      const { scenario, prompt, timestamp } = JSON.parse(pendingScenarioData);

      // Only process if recent (within 5 minutes)
      if (Date.now() - timestamp < 5 * 60 * 1000) {
        // Clear storage immediately to prevent re-processing
        sessionStorage.removeItem("pendingScenarioAnalysis");

        // Show scenario context indicator
        showScenarioContextIndicator(scenario);

        // Set the prompt and trigger send
        chatInput.value = prompt;

        // Slight delay to ensure UI is ready
        setTimeout(() => {
          sendMessage();
        }, 100);
      } else {
        // Expired, clear it
        sessionStorage.removeItem("pendingScenarioAnalysis");
      }
    } catch (e) {
      console.error("Error parsing pending scenario:", e);
      sessionStorage.removeItem("pendingScenarioAnalysis");
    }
  }

  // Check for pending store query from dashboard
  if (window.pendingChatbotQuery && window.pendingChatbotQuery.storeId) {
    const storeId = window.pendingChatbotQuery.storeId;
    // Clear the pending query
    window.pendingChatbotQuery = null;
    // Set the input and send the message
    chatInput.value = `Show me information about store ${storeId}`;
    sendMessage();
  }
}
