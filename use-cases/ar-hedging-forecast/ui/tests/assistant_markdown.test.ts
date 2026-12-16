/**
 * Tests of the small Markdown parser used for assistant answers.
 *
 * Run from ui/:
 *   npm test
 */
import test from "node:test";
import assert from "node:assert/strict";

import { parseInline, parseMarkdown } from "../src/assistant/markdown.ts";

test("inline bold, italic and code segments", () => {
  assert.deepEqual(parseInline("USD **1,200** is *above* `P90`"), [
    { text: "USD " },
    { text: "1,200", bold: true },
    { text: " is " },
    { text: "above", italic: true },
    { text: " " },
    { text: "P90", code: true }
  ]);
});

test("headings, lists, tables and paragraphs become separate blocks", () => {
  const blocks = parseMarkdown(
    [
      "### Summary",
      "Two entities are pending.",
      "- OTHR",
      "- DEMO",
      "",
      "| Currency | AI | BP |",
      "|---|---:|---:|",
      "| USD | 10 | 12 |",
      "1. Check",
      "2. Approve"
    ].join("\n")
  );
  assert.deepEqual(
    blocks.map((b) => b.type),
    ["heading", "paragraph", "list", "table", "list"]
  );
  const table = blocks[3];
  assert.equal(table.type, "table");
  if (table.type === "table") {
    assert.equal(table.header.length, 3);
    assert.deepEqual(table.rows[0][0], [{ text: "USD" }]);
  }
  const ordered = blocks[4];
  assert.ok(ordered.type === "list" && ordered.ordered);
});

test("HTML in the answer stays plain text", () => {
  const blocks = parseMarkdown("<img src=x onerror=alert(1)>");
  assert.deepEqual(blocks, [{ type: "paragraph", lines: [[{ text: "<img src=x onerror=alert(1)>" }]] }]);
});

test("an unfinished code fence while streaming is still a code block", () => {
  const blocks = parseMarkdown("```\nline 1");
  assert.deepEqual(blocks, [{ type: "code", text: "line 1" }]);
});
