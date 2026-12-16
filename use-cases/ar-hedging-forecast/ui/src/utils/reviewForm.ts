/**
 * Rules of the Business Partner Review form on the currency review page (/bp/review/:currency).
 *
 * The form edits two values of one submission line, each with its own business reason:
 * - cash receipts (the punctual cash forecast, BP_VALUE_DC): a reason of at least
 *   MIN_REASON_LENGTH characters is always required, as the API enforces (EditLineRequest);
 * - expected invoice postings (open item exposure, BP_INVOICES_DC): a reason is required only when
 *   the value differs from the AI invoice forecast, as the repository enforces.
 *
 * One Save button sends only the values that changed. These pure functions decide what changed, what
 * is still missing, and the sentence that tells the user why Save is disabled, so the page and the
 * tests share one set of rules.
 */
import type { SubmissionLine } from "../types/workbench";

/** Shortest business reason the API accepts. */
export const MIN_REASON_LENGTH = 5;

/** Amounts closer than this (half a cent) count as equal. */
const AMOUNT_TOLERANCE = 0.005;

/** What the user has typed in one block of the form. */
export interface ReviewDraft {
  /** Amount in document currency; null when the box is empty or not a number. */
  amountDc: number | null;
  /** Business reason as typed. */
  reason: string;
}

/** Result of checking one block of the form. */
export interface BlockState {
  /** True when the amount or the reason differs from what is saved. */
  dirty: boolean;
  /** True when this block needs a reason of MIN_REASON_LENGTH or more characters. */
  needsReason: boolean;
  /** Why this block cannot be saved, or null when it can. */
  error: string | null;
}

/**
 * Compare two optional amounts with a half-cent tolerance.
 *
 * Args:
 *   a, b: amounts or null.
 * Returns:
 *   True when both are null or both are numbers less than half a cent apart.
 */
export function sameAmount(a: number | null | undefined, b: number | null | undefined): boolean {
  if (a == null || b == null) return a == null && b == null;
  return Math.abs(a - b) < AMOUNT_TOLERANCE;
}

/** Message for a reason that is too short, naming the block and the characters typed so far. */
function reasonMessage(block: string, reason: string): string {
  const typed = reason.trim().length;
  return `${block}: the business reason needs at least ${MIN_REASON_LENGTH} characters (${typed} typed).`;
}

/**
 * Check the cash receipts block.
 *
 * Args:
 *   line: saved submission line.
 *   draft: amount and reason the user typed.
 * Returns:
 *   BlockState; `needsReason` is always true (the API requires a reason on every cash edit).
 */
export function cashBlockState(line: SubmissionLine, draft: ReviewDraft): BlockState {
  const dirty =
    !sameAmount(draft.amountDc, line.bp_value_dc) ||
    draft.reason.trim() !== (line.bp_reason ?? "").trim();
  let error: string | null = null;
  if (draft.amountDc === null || !Number.isFinite(draft.amountDc) || draft.amountDc < 0) {
    error = "Cash receipts: enter an amount of 0 or more.";
  } else if (draft.reason.trim().length < MIN_REASON_LENGTH) {
    error = reasonMessage("Cash receipts", draft.reason);
  }
  return { dirty, needsReason: true, error };
}

/**
 * Check the expected invoice postings block.
 *
 * Args:
 *   line: saved submission line.
 *   draft: amount and reason the user typed.
 * Returns:
 *   BlockState; `needsReason` is true when the amount differs from the AI invoice forecast by a
 *   cent or more, or when there is no AI value to compare with.
 */
export function invoicesBlockState(line: SubmissionLine, draft: ReviewDraft): BlockState {
  const dirty =
    !sameAmount(draft.amountDc, line.bp_invoices_dc) ||
    draft.reason.trim() !== (line.bp_invoices_reason ?? "").trim();
  const needsReason =
    line.ai_invoices_dc == null ||
    draft.amountDc === null ||
    Math.abs(draft.amountDc - line.ai_invoices_dc) >= 0.01;
  let error: string | null = null;
  if (draft.amountDc === null || !Number.isFinite(draft.amountDc) || draft.amountDc < 0) {
    error = "Invoice postings: enter an amount of 0 or more.";
  } else if (needsReason && draft.reason.trim().length < MIN_REASON_LENGTH) {
    error = reasonMessage("Invoice postings", draft.reason);
  }
  return { dirty, needsReason, error };
}

/**
 * Decide whether Save is possible and, when it is not, why.
 *
 * Args:
 *   isEditable: true while the submission is in DRAFT.
 *   cash: state of the cash receipts block.
 *   invoices: state of the invoice postings block.
 * Returns:
 *   `canSave` and `blocker`: the sentence to show next to the disabled Save button, or null when
 *   Save is possible or nothing has changed yet.
 */
export function saveState(
  isEditable: boolean,
  cash: BlockState,
  invoices: BlockState
): { canSave: boolean; blocker: string | null } {
  if (!isEditable) {
    return { canSave: false, blocker: "This submission is no longer a draft and cannot be edited." };
  }
  if (!cash.dirty && !invoices.dirty) return { canSave: false, blocker: null };
  const blocker = (cash.dirty ? cash.error : null) ?? (invoices.dirty ? invoices.error : null);
  return { canSave: blocker === null, blocker };
}
