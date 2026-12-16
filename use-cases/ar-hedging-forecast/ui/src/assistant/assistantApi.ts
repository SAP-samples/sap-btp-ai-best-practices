/**
 * HTTP calls of the Joule chat assistant (`/api/assistant`).
 *
 * Uses the same CSRF handling, role header and company-code header as every
 * other API call (`services/api.ts`). The chat turn itself is a streaming
 * POST whose body is a Server-Sent Events stream (see `sse.ts`).
 */
import { API_BASE_URL, buildHeaders, checked, csrfFetch, request } from "../services/api";
import { readSseStream, type SseEvent } from "./sse";

/** Screen the user is on; sent with each message as a hint for the assistant. */
export interface AssistantPageContext {
  route?: string;
  cycle?: string;
  currency?: string;
  company_code?: string;
}

/** Body of one chat turn. */
export interface AssistantChatBody {
  session_id: string;
  message: string;
  decision?: "approve" | "reject";
  page_context?: AssistantPageContext;
}

/**
 * Start a new conversation for the active role.
 *
 * @returns The new session id.
 */
export async function createAssistantSession(): Promise<string> {
  const result = await request<{ session_id: string; role: string }>("/api/assistant/sessions", "POST", {});
  return result.session_id;
}

/**
 * Forget a conversation on the server (best effort).
 *
 * @param sessionId - Session to delete.
 */
export async function deleteAssistantSession(sessionId: string): Promise<void> {
  await request(`/api/assistant/sessions/${encodeURIComponent(sessionId)}`, "DELETE");
}

/**
 * Send one chat turn and stream its events.
 *
 * @param body - Session id, message, optional decision and page context.
 * @param onEvent - Called for each SSE event as it arrives.
 * @param signal - Abort signal (closing the panel cancels the request).
 * @throws ApiError for non-2xx responses (404 = session gone, 401 = signed out).
 */
export async function streamAssistantChat(
  body: AssistantChatBody,
  onEvent: (event: SseEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const response = await checked(
    await csrfFetch(`${API_BASE_URL}/api/assistant/chat`, {
      method: "POST",
      headers: buildHeaders({ Accept: "text/event-stream" }),
      body: JSON.stringify(body),
      signal
    })
  );
  if (!response.body) {
    throw new Error("The assistant response could not be read");
  }
  await readSseStream(response.body, onEvent);
}
