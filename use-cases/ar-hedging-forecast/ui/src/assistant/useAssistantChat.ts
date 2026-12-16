/**
 * State and logic of the Joule chat panel.
 *
 * - Creates a server session lazily on the first message, and starts a new
 *   one whenever the active role or company code changes (the assistant's
 *   scope depends on both).
 * - Sends each message with the current page context (route, cycle, company
 *   code) and turns the SSE events into transcript entries: live progress
 *   steps, streamed answer text, confirmation cards, action results, errors.
 * - Executes `client_action` navigation only to routes of the active role.
 * - Refreshes the workbench data after a confirmed action changed something.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router";

import { isPathAllowedForRole } from "../routes";
import { ApiError } from "../services/api";
import { useUserSession } from "../state/UserSessionContext";
import {
  createAssistantSession,
  deleteAssistantSession,
  streamAssistantChat,
  type AssistantPageContext
} from "./assistantApi";
import type { SseEvent } from "./sse";

/** One tool step shown under an answer while the assistant works. */
export interface ProgressStep {
  tool: string;
  label: string;
  status: "running" | "done" | "error";
}

/** One line of a confirmation card. */
export interface ActionDetail {
  label: string;
  value: string;
}

/** Proposed write action waiting for the user's decision. */
export interface ActionCard {
  tool: string;
  title: string;
  details: ActionDetail[];
}

/** One entry of the conversation transcript. */
export type TranscriptEntry =
  | { id: number; kind: "user"; text: string }
  | { id: number; kind: "assistant"; text: string; streaming: boolean; steps: ProgressStep[] }
  | { id: number; kind: "confirmation"; cards: ActionCard[]; state: "pending" | "approved" | "rejected" }
  | { id: number; kind: "action"; ok: boolean; cancelled?: boolean; message: string }
  | { id: number; kind: "error"; text: string };

let nextId = 1;

/**
 * @returns Transcript, busy flag and the actions of the chat panel.
 */
export function useAssistantChat() {
  const navigate = useNavigate();
  const location = useLocation();
  const { activeRole, selectedCompanyCode, selectedCycle, refreshAll } = useUserSession();

  const [entries, setEntries] = useState<TranscriptEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const sessionRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // A new role or company code means a new scope: start a fresh conversation.
  useEffect(() => {
    abortRef.current?.abort();
    const previous = sessionRef.current;
    sessionRef.current = null;
    setEntries([]);
    setBusy(false);
    if (previous) void deleteAssistantSession(previous).catch(() => undefined);
  }, [activeRole, selectedCompanyCode]);

  // Cancel a running request when the panel unmounts (closed).
  useEffect(() => () => abortRef.current?.abort(), []);

  const update = useCallback((id: number, change: (entry: TranscriptEntry) => TranscriptEntry) => {
    setEntries((list) => list.map((entry) => (entry.id === id ? change(entry) : entry)));
  }, []);

  const pageContext = useCallback((): AssistantPageContext => {
    const context: AssistantPageContext = { route: location.pathname };
    if (selectedCycle) context.cycle = selectedCycle;
    const entity = /^\/hm\/consolidation\/([A-Za-z0-9]{2,10})/.exec(location.pathname)?.[1];
    const company = entity ?? selectedCompanyCode;
    if (company) context.company_code = company;
    return context;
  }, [location.pathname, selectedCycle, selectedCompanyCode]);

  const handleEvent = useCallback(
    (answerId: number, event: SseEvent) => {
      const data = event.data;
      switch (event.event) {
        case "progress": {
          const step = data as unknown as ProgressStep;
          update(answerId, (entry) => {
            if (entry.kind !== "assistant") return entry;
            const steps = [...entry.steps];
            if (step.status === "running") {
              steps.push(step);
            } else {
              const index = steps.map((s) => s.tool === step.tool && s.status === "running").lastIndexOf(true);
              if (index >= 0) steps[index] = { ...steps[index], status: step.status };
              else steps.push(step);
            }
            return { ...entry, steps };
          });
          break;
        }
        case "token":
          update(answerId, (entry) =>
            entry.kind === "assistant" ? { ...entry, text: entry.text + String(data.text ?? "") } : entry
          );
          break;
        case "final":
          update(answerId, (entry) =>
            entry.kind === "assistant" ? { ...entry, text: String(data.text ?? ""), streaming: false } : entry
          );
          break;
        case "confirmation":
          update(answerId, (entry) =>
            entry.kind === "assistant" ? { ...entry, text: String(data.text ?? ""), streaming: false } : entry
          );
          setEntries((list) => [
            ...list,
            { id: nextId++, kind: "confirmation", cards: (data.cards as ActionCard[]) ?? [], state: "pending" }
          ]);
          break;
        case "action_result": {
          // Shown right before the answer that reports on the action.
          const ok = Boolean(data.ok);
          const result: TranscriptEntry = {
            id: nextId++,
            kind: "action",
            ok,
            cancelled: Boolean(data.cancelled),
            message: String(data.message ?? (ok ? "Done" : "Failed"))
          };
          setEntries((list) => {
            const index = list.findIndex((entry) => entry.id === answerId);
            return index < 0 ? [...list, result] : [...list.slice(0, index), result, ...list.slice(index)];
          });
          if (ok) refreshAll();
          break;
        }
        case "client_action": {
          const path = String(data.path ?? "");
          if (data.type === "navigate" && path && isPathAllowedForRole(path, activeRole)) navigate(path);
          break;
        }
        case "error":
          setEntries((list) => [...list, { id: nextId++, kind: "error", text: String(data.message ?? "Error") }]);
          break;
        default:
          break;
      }
    },
    [activeRole, navigate, refreshAll, update]
  );

  const run = useCallback(
    async (message: string, decision?: "approve" | "reject", userText?: string) => {
      if (busy) return;
      setBusy(true);
      const answerId = nextId++;
      setEntries((list) => [
        ...list,
        ...(userText ? [{ id: nextId++, kind: "user" as const, text: userText }] : []),
        { id: answerId, kind: "assistant", text: "", streaming: true, steps: [] }
      ]);
      const controller = new AbortController();
      abortRef.current = controller;
      const send = async (retry: boolean): Promise<void> => {
        sessionRef.current ??= await createAssistantSession();
        try {
          await streamAssistantChat(
            { session_id: sessionRef.current, message, decision, page_context: pageContext() },
            (event) => handleEvent(answerId, event),
            controller.signal
          );
        } catch (error) {
          // Session lost (e.g. server restart with in-memory store): retry once with a new one.
          if (retry && !decision && error instanceof ApiError && error.status === 404) {
            sessionRef.current = null;
            return send(false);
          }
          throw error;
        }
      };
      try {
        await send(true);
      } catch (error) {
        if (!controller.signal.aborted) {
          const text = error instanceof ApiError ? error.detail : "The assistant is not reachable right now.";
          setEntries((list) => [...list, { id: nextId++, kind: "error", text }]);
        }
      } finally {
        update(answerId, (entry) => (entry.kind === "assistant" ? { ...entry, streaming: false } : entry));
        setEntries((list) => list.filter((e) => !(e.id === answerId && e.kind === "assistant" && !e.text && !e.steps.length)));
        setBusy(false);
      }
    },
    [busy, handleEvent, pageContext, update]
  );

  /**
   * Send a user message. A card still waiting for a decision is cancelled:
   * the server treats a new message as "not approved".
   */
  const sendMessage = useCallback(
    (text: string) => {
      setEntries((list) =>
        list.map((entry) =>
          entry.kind === "confirmation" && entry.state === "pending" ? { ...entry, state: "rejected" } : entry
        )
      );
      return run(text.trim(), undefined, text.trim());
    },
    [run]
  );

  /** Answer a confirmation card (Confirm / Cancel). */
  const decide = useCallback(
    (entryId: number, decision: "approve" | "reject") => {
      update(entryId, (entry) =>
        entry.kind === "confirmation" ? { ...entry, state: decision === "approve" ? "approved" : "rejected" } : entry
      );
      void run("", decision, decision === "approve" ? "Confirm" : "Cancel");
    },
    [run, update]
  );

  /** Start over: forget the server conversation and clear the transcript. */
  const reset = useCallback(() => {
    abortRef.current?.abort();
    const previous = sessionRef.current;
    sessionRef.current = null;
    setEntries([]);
    setBusy(false);
    if (previous) void deleteAssistantSession(previous).catch(() => undefined);
  }, []);

  return { entries, busy, sendMessage, decide, reset };
}
