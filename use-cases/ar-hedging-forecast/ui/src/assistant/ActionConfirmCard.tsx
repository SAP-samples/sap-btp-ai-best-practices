/**
 * Confirmation card of an action the assistant proposes (approve, submit, nudge...).
 *
 * The title and details come from the server (`describe_action`), built from
 * the tool arguments only, so the user confirms exactly what will run. The
 * action runs only after "Confirm"; "Cancel" (or typing a new message)
 * discards it.
 */
import { Button, Icon } from "@ui5/webcomponents-react";

import type { ActionCard } from "./useAssistantChat";

interface Props {
  cards: ActionCard[];
  state: "pending" | "approved" | "rejected";
  disabled: boolean;
  onDecide: (decision: "approve" | "reject") => void;
}

/**
 * @returns The confirmation card with Confirm / Cancel buttons while pending.
 */
export default function ActionConfirmCard({ cards, state, disabled, onDecide }: Props) {
  return (
    <div className={`assistant-confirm assistant-confirm--${state}`}>
      <div className="assistant-confirm__head">
        <Icon name="warning2" className="assistant-confirm__icon" />
        <span>Please confirm this action</span>
      </div>
      {cards.map((card, index) => (
        <div key={index} className="assistant-confirm__card">
          <div className="assistant-confirm__title">{card.title}</div>
          <dl>
            {card.details.map((detail) => (
              <div key={detail.label} className="assistant-confirm__row">
                <dt>{detail.label}</dt>
                <dd>{detail.value}</dd>
              </div>
            ))}
          </dl>
        </div>
      ))}
      {state === "pending" ? (
        <div className="assistant-confirm__actions">
          <Button design="Transparent" disabled={disabled} onClick={() => onDecide("reject")}>
            Cancel
          </Button>
          <Button design="Emphasized" disabled={disabled} onClick={() => onDecide("approve")}>
            Confirm
          </Button>
        </div>
      ) : (
        <div className="assistant-confirm__state">{state === "approved" ? "Confirmed" : "Cancelled"}</div>
      )}
    </div>
  );
}
