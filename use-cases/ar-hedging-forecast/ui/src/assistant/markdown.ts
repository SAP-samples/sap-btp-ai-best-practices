/**
 * Small Markdown parser for assistant answers (no HTML, no dependencies).
 *
 * The assistant answers with simple Markdown: paragraphs, headings, bullet and
 * numbered lists, tables, code blocks and inline bold / italic / code. This
 * parser turns that text into plain data (blocks and inline segments) that
 * `MarkdownMessage.tsx` renders as React elements. Text is never inserted as
 * HTML, so model output cannot inject markup or scripts.
 *
 * Pure functions, unit-tested in tests/assistant_markdown.test.ts.
 */

/** Inline text piece with its style. */
export interface InlineSegment {
  text: string;
  bold?: boolean;
  italic?: boolean;
  code?: boolean;
}

/** One block of the parsed answer. */
export type MarkdownBlock =
  | { type: "heading"; level: number; content: InlineSegment[] }
  | { type: "paragraph"; lines: InlineSegment[][] }
  | { type: "list"; ordered: boolean; items: InlineSegment[][] }
  | { type: "table"; header: InlineSegment[][]; rows: InlineSegment[][][] }
  | { type: "code"; text: string };

const INLINE_PATTERN = /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\s][^*]*\*|_[^_\s][^_]*_)/g;

/**
 * Split one line into styled inline segments.
 *
 * @param text - Raw line text.
 * @returns Segments with bold / italic / code flags.
 */
export function parseInline(text: string): InlineSegment[] {
  const segments: InlineSegment[] = [];
  let last = 0;
  for (const match of text.matchAll(INLINE_PATTERN)) {
    const token = match[0];
    const start = match.index ?? 0;
    if (start > last) segments.push({ text: text.slice(last, start) });
    if (token.startsWith("**") || token.startsWith("__")) {
      segments.push({ text: token.slice(2, -2), bold: true });
    } else if (token.startsWith("`")) {
      segments.push({ text: token.slice(1, -1), code: true });
    } else {
      segments.push({ text: token.slice(1, -1), italic: true });
    }
    last = start + token.length;
  }
  if (last < text.length) segments.push({ text: text.slice(last) });
  return segments;
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

const TABLE_SEPARATOR = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const BULLET = /^\s*[-*+]\s+(.*)$/;
const NUMBERED = /^\s*\d+[.)]\s+(.*)$/;
const HEADING = /^(#{1,4})\s+(.*)$/;

/**
 * Parse an assistant answer into blocks.
 *
 * @param source - Markdown text (may be partial while streaming).
 * @returns Ordered blocks.
 */
export function parseMarkdown(source: string): MarkdownBlock[] {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const blocks: MarkdownBlock[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }
    if (line.trim().startsWith("```")) {
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        body.push(lines[i]);
        i += 1;
      }
      i += 1; // closing fence (or end of text while streaming)
      blocks.push({ type: "code", text: body.join("\n") });
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length, content: parseInline(heading[2]) });
      i += 1;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1])) {
      const header = splitTableRow(line).map(parseInline);
      const rows: InlineSegment[][][] = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        rows.push(splitTableRow(lines[i]).map(parseInline));
        i += 1;
      }
      blocks.push({ type: "table", header, rows });
      continue;
    }
    if (BULLET.test(line) || NUMBERED.test(line)) {
      const ordered = !BULLET.test(line);
      const pattern = ordered ? NUMBERED : BULLET;
      const items: InlineSegment[][] = [];
      while (i < lines.length && pattern.test(lines[i])) {
        items.push(parseInline((pattern.exec(lines[i]) as RegExpExecArray)[1]));
        i += 1;
      }
      blocks.push({ type: "list", ordered, items });
      continue;
    }
    const paragraph: InlineSegment[][] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !HEADING.test(lines[i]) &&
      !BULLET.test(lines[i]) &&
      !NUMBERED.test(lines[i]) &&
      !lines[i].trim().startsWith("```") &&
      !(lines[i].includes("|") && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1]))
    ) {
      paragraph.push(parseInline(lines[i]));
      i += 1;
    }
    blocks.push({ type: "paragraph", lines: paragraph });
  }
  return blocks;
}
