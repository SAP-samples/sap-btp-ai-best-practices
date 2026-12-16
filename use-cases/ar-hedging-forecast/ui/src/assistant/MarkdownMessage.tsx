/**
 * Renders an assistant answer (Markdown subset) as React elements.
 *
 * Parsing is done by `markdown.ts`; every piece of text is rendered as a
 * React text node, never as HTML.
 */
import { Fragment } from "react";

import { parseMarkdown, type InlineSegment } from "./markdown";

function Inline({ segments }: { segments: InlineSegment[] }) {
  return (
    <>
      {segments.map((seg, index) => {
        if (seg.code) return <code key={index}>{seg.text}</code>;
        if (seg.bold) return <strong key={index}>{seg.text}</strong>;
        if (seg.italic) return <em key={index}>{seg.text}</em>;
        return <Fragment key={index}>{seg.text}</Fragment>;
      })}
    </>
  );
}

/**
 * @param props.text - Markdown text of the answer (may be partial while streaming).
 * @returns The formatted answer.
 */
export default function MarkdownMessage({ text }: { text: string }) {
  const blocks = parseMarkdown(text);
  return (
    <div className="assistant-markdown">
      {blocks.map((block, index) => {
        switch (block.type) {
          case "heading":
            return (
              <p key={index} className={`assistant-md-heading assistant-md-heading--${block.level}`}>
                <Inline segments={block.content} />
              </p>
            );
          case "list": {
            const items = block.items.map((item, i) => (
              <li key={i}>
                <Inline segments={item} />
              </li>
            ));
            return block.ordered ? <ol key={index}>{items}</ol> : <ul key={index}>{items}</ul>;
          }
          case "table":
            return (
              <div key={index} className="assistant-md-table-wrap">
                <table className="assistant-md-table">
                  <thead>
                    <tr>
                      {block.header.map((cell, i) => (
                        <th key={i}>
                          <Inline segments={cell} />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {block.rows.map((row, r) => (
                      <tr key={r}>
                        {row.map((cell, c) => (
                          <td key={c}>
                            <Inline segments={cell} />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          case "code":
            return (
              <pre key={index} className="assistant-md-code">
                {block.text}
              </pre>
            );
          default:
            return (
              <p key={index}>
                {block.lines.map((line, i) => (
                  <Fragment key={i}>
                    {i > 0 && <br />}
                    <Inline segments={line} />
                  </Fragment>
                ))}
              </p>
            );
        }
      })}
    </div>
  );
}
