/**
 * Parser tests for the chat assistant's Server-Sent Events stream.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { parseSseBuffer, readSseStream, type SseEvent } from "../src/assistant/sse.ts";

test("complete events are parsed and the unfinished tail is kept", () => {
  const buffer =
    'event: progress\ndata: {"tool":"get_submission","status":"running"}\n\n' +
    ": keep-alive\n\n" +
    'event: token\ndata: {"text":"Hel';
  const { events, rest } = parseSseBuffer(buffer);
  assert.deepEqual(events, [{ event: "progress", data: { tool: "get_submission", status: "running" } }]);
  assert.equal(rest, 'event: token\ndata: {"text":"Hel');
});

test("CRLF line endings and malformed JSON do not break the stream", () => {
  const { events } = parseSseBuffer('event: a\r\ndata: {"x":1}\r\n\r\nevent: b\ndata: {oops\n\nevent: c\ndata: {}\n\n');
  assert.deepEqual(events.map((e) => e.event), ["a", "c"]);
});

test("readSseStream decodes events split across network chunks", async () => {
  const encoder = new TextEncoder();
  const parts = ['event: token\ndata: {"text":"Hel', 'lo"}\n\nevent: final\ndata: {"text":"Hello"}', "\n\n"];
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      parts.forEach((p) => controller.enqueue(encoder.encode(p)));
      controller.close();
    }
  });
  const seen: SseEvent[] = [];
  await readSseStream(body, (e) => seen.push(e));
  assert.deepEqual(seen, [
    { event: "token", data: { text: "Hello" } },
    { event: "final", data: { text: "Hello" } }
  ]);
});
