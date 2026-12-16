/**
 * Small (i) button placed next to an AI number. It opens a popover titled
 * "Data source: <title>" that explains where the number comes from.
 *
 * The content is built by the pure helpers in utils/dataSources.ts from fields the API
 * already returns; this component only renders it. An optional `children` block is shown
 * under the text (for example the source decomposition bar).
 *
 * Keyboard: the button is focusable; Escape closes the popover and UI5 returns focus to
 * the button.
 */
import { useState, type ReactNode } from "react";
import { Button, ResponsivePopover } from "@ui5/webcomponents-react";

import type { DataSourceContent } from "../utils/dataSources";

interface DataSourceButtonProps {
  /** Title, paragraphs and optional rows of the explanation. */
  content: DataSourceContent;
  /** Optional extra block shown under the text. */
  children?: ReactNode;
}

/**
 * Info button with its data-source popover.
 *
 * @param props see DataSourceButtonProps.
 * @returns the button (the popover is rendered next to it while open).
 */
export function DataSourceButton({ content, children }: DataSourceButtonProps) {
  // Element that opened the popover; null while closed.
  const [opener, setOpener] = useState<HTMLElement | null>(null);
  const label = `Data source: ${content.title}`;

  return (
    <>
      <Button
        className="data-source-button"
        design="Transparent"
        icon="information"
        tooltip={label}
        accessibleName={label}
        accessibilityAttributes={{ hasPopup: "dialog" }}
        onClick={(event) => {
          // Stop the click from reaching row or card click handlers around the button.
          event.stopPropagation();
          setOpener(opener ? null : (event.currentTarget as HTMLElement));
        }}
      />
      {opener && (
        <ResponsivePopover
          open
          opener={opener}
          placement="Bottom"
          headerText={label}
          className="data-source-popover"
          onClose={() => setOpener(null)}
        >
          <div className="data-source-body">
            {content.paragraphs.map((text, idx) => (
              <p key={idx}>{text}</p>
            ))}
            {content.rows && content.rows.length > 0 && (
              <dl className="data-source-rows">
                {content.rows.map((row) => (
                  <div key={row.label} className="data-source-row">
                    <dt>{row.label}</dt>
                    <dd>{row.value}</dd>
                  </div>
                ))}
              </dl>
            )}
            {children}
          </div>
        </ResponsivePopover>
      )}
    </>
  );
}
