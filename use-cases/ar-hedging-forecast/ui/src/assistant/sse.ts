/**
 * Minimal Server-Sent Events (SSE) parser for the chat assistant stream.
 *
 * The browser's EventSource only supports GET, but a chat turn is a POST
 * (with CSRF token), so the response body is read with fetch + ReadableStream
 * and parsed here. Pure functions, unit-tested in tests/assistant_sse.test.ts.
 *
 * Wire format (one event per block, blocks separated by a blank line):
 *   event: progress
 *   data: {"tool":"get_submission","label":"Reading the submission","status":"running"}
 * Lines starting with ":" are keep-alive comments and are ignored.
 */

/** One decoded SSE event: its name and its JSON data. */
export interface SseEvent {
  event: string;
  data: Record<string, unknown>;
}

/**
 * Split a text buffer into complete events and the unfinished remainder.
 *
 * @param buffer - Text received so far (may end in the middle of an event).
 * @returns Complete events and the remaining text to keep for the next chunk.
 */
export function parseSseBuffer(buffer: string): { events: SseEvent[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events: SseEvent[] = [];
  for (const block of blocks) {
    let name = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) name = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (dataLines.length === 0) continue;
    try {
      events.push({ event: name, data: JSON.parse(dataLines.join("\n")) as Record<string, unknown> });
    } catch {
      /* Ignore a malformed event instead of breaking the whole stream. */
    }
  }
  return { events, rest };
}

/**
 * Read a streaming response body and call `onEvent` for every SSE event.
 *
 * @param body - `response.body` of the chat request.
 * @param onEvent - Callback per decoded event, in order.
 */
export async function readSseStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (event: SseEvent) => void
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSseBuffer(buffer);
    buffer = parsed.rest;
    parsed.events.forEach(onEvent);
  }
  buffer += decoder.decode();
  parseSseBuffer(`${buffer}\n\n`).events.forEach(onEvent);
}
