/**
 * Collapsible panel that shows the result of a backend call.
 * Stays collapsed until the first result (or loading message) exists, mirroring
 * the behavior of the original template's response panels.
 */
import { Panel } from "@ui5/webcomponents-react";

/** Visual tone of the result text. */
export type ResultTone = "neutral" | "positive" | "negative";

const TONE_COLORS: Record<ResultTone, string | undefined> = {
  neutral: undefined,
  positive: "var(--sapPositiveColor)",
  negative: "var(--sapNegativeColor)"
};

/**
 * @param props.headerText - Panel title.
 * @param props.content - Text to show; `null` keeps the panel collapsed.
 * @param props.tone - Optional color tone for success/error states.
 * @returns The result panel.
 */
export default function ResultPanel({
  headerText,
  content,
  tone = "neutral"
}: {
  headerText: string;
  content: string | null;
  tone?: ResultTone;
}) {
  return (
    <Panel headerText={headerText} collapsed={content === null} style={{ marginTop: "1rem" }}>
      <div style={{ padding: "1rem", whiteSpace: "pre-wrap", minHeight: "50px", color: TONE_COLORS[tone] }}>
        {content}
      </div>
    </Panel>
  );
}
