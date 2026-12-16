/**
 * Joule chat panel, opened from the diamond button in the ShellBar.
 *
 * A floating card on the right side of the workbench:
 * - empty state "How can I help?" with example questions for the active role,
 * - transcript: user messages, assistant answers (Markdown, streamed live)
 *   with the tool steps the assistant ran, confirmation cards, action results,
 * - message box (Enter sends, Shift+Enter adds a line).
 *
 * All logic lives in `useAssistantChat`; this file is layout only.
 */
import { useEffect, useRef, useState } from "react";
import { BusyIndicator, Button, Icon } from "@ui5/webcomponents-react";

import { useAppUi } from "../state/AppUiContext";
import { useUserSession } from "../state/UserSessionContext";
import type { AppRole } from "../types/workbench";
import { ROLE_LABELS } from "../utils/format";
import ActionConfirmCard from "./ActionConfirmCard";
import MarkdownMessage from "./MarkdownMessage";
import { useAssistantChat, type ProgressStep, type TranscriptEntry } from "./useAssistantChat";
import "./assistant.css";

/** Example questions per role, shown while the conversation is empty. */
const SUGGESTIONS: Record<AppRole, string[]> = {
  business_partner: [
    "What is missing before I can submit my forecast?",
    "Which customers drive the USD forecast this month?",
    "Why is the GBP forecast marked as low confidence?"
  ],
  hedge_manager: [
    "Which entities have not submitted yet?",
    "Which Business Partner changes need a closer look?",
    "What are the top risk alerts of this cycle?"
  ],
  auditor: [
    "Were Business Partner changes more accurate than the AI?",
    "Are there overrides without a written reason?",
    "Who approved the forecast of the last cycle, and when?"
  ]
};

function StepLine({ step }: { step: ProgressStep }) {
  return (
    <div className={`assistant-step assistant-step--${step.status}`}>
      {step.status === "running" ? (
        <BusyIndicator active size="S" className="assistant-step__busy" />
      ) : (
        <Icon name={step.status === "error" ? "error" : "accept"} className="assistant-step__icon" />
      )}
      <span>{step.label}</span>
    </div>
  );
}

/**
 * @returns The floating Joule chat panel.
 */
export default function AssistantPanel() {
  const { setAssistantOpen } = useAppUi();
  const { activeRole } = useUserSession();
  const { entries, busy, sendMessage, decide, reset } = useAssistantChat();
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [entries]);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  const submit = (text: string) => {
    if (!text.trim() || busy) return;
    setDraft("");
    void sendMessage(text);
  };

  const renderEntry = (entry: TranscriptEntry) => {
    switch (entry.kind) {
      case "user":
        return (
          <div key={entry.id} className="assistant-bubble assistant-bubble--user">
            {entry.text}
          </div>
        );
      case "assistant":
        return (
          <div key={entry.id} className="assistant-answer">
            {entry.steps.length > 0 && (
              <div className="assistant-steps">
                {entry.steps.map((step, i) => (
                  <StepLine key={i} step={step} />
                ))}
              </div>
            )}
            {entry.text ? (
              <MarkdownMessage text={entry.text} />
            ) : (
              entry.streaming && <BusyIndicator active size="S" className="assistant-thinking" />
            )}
          </div>
        );
      case "confirmation":
        return (
          <ActionConfirmCard
            key={entry.id}
            cards={entry.cards}
            state={entry.state}
            disabled={busy}
            onDecide={(decision) => decide(entry.id, decision)}
          />
        );
      case "action": {
        const tone = entry.ok ? "ok" : entry.cancelled ? "neutral" : "error";
        const icon = entry.ok ? "sys-enter-2" : entry.cancelled ? "cancel" : "error";
        return (
          <div key={entry.id} className={`assistant-status assistant-status--${tone}`}>
            <Icon name={icon} />
            <span>{entry.message}</span>
          </div>
        );
      }
      default:
        return (
          <div key={entry.id} className="assistant-status assistant-status--error">
            <Icon name="error" />
            <span>{entry.text}</span>
          </div>
        );
    }
  };

  const inputBox = (
    <div className="assistant-input">
      <textarea
        ref={inputRef}
        value={draft}
        rows={entries.length ? 2 : 3}
        maxLength={4000}
        placeholder="Message Joule..."
        aria-label="Message Joule"
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit(draft);
          }
        }}
      />
      <Button
        className="assistant-send"
        design="Emphasized"
        icon="paper-plane"
        tooltip="Send"
        accessibleName="Send"
        disabled={busy || !draft.trim()}
        onClick={() => submit(draft)}
      />
    </div>
  );

  return (
    <aside className="assistant-panel" aria-label="Joule assistant">
      <header className="assistant-header">
        <div className="assistant-header__title">
          <Icon name="da" className="assistant-header__icon" />
          <span>Joule</span>
          <span className="assistant-header__role">{ROLE_LABELS[activeRole]}</span>
        </div>
        <div className="assistant-header__actions">
          {entries.length > 0 && (
            <Button icon="restart" design="Transparent" tooltip="New conversation" onClick={reset} />
          )}
          <Button
            icon="decline"
            design="Transparent"
            tooltip="Close"
            className="assistant-close"
            onClick={() => setAssistantOpen(false)}
          />
        </div>
      </header>

      {entries.length === 0 ? (
        <div className="assistant-empty">
          <Icon name="da" className="assistant-empty__icon" />
          <div className="assistant-empty__title">How can I help?</div>
          <div className="assistant-empty__subtitle">
            Ask about forecasts, customers, submissions and controls you can access as{" "}
            {ROLE_LABELS[activeRole]}.
          </div>
          {inputBox}
          <div className="assistant-suggestions">
            {SUGGESTIONS[activeRole].map((text) => (
              <button key={text} type="button" className="assistant-suggestion" onClick={() => submit(text)}>
                {text}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <>
          <div className="assistant-transcript">
            {entries.map(renderEntry)}
            <div ref={endRef} />
          </div>
          {inputBox}
        </>
      )}

      <footer className="assistant-footer">AI can make mistakes. Verify results.</footer>
    </aside>
  );
}
