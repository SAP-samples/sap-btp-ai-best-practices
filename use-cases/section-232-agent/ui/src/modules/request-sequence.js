/**
 * Request-sequence guard for pages that apply server responses to shared state.
 *
 * Problem (finding #68): the product detail page keeps one `state` object for
 * whichever item is open. If the user opens item B while a request for item A
 * is still running, A's late response would overwrite B's state, and the next
 * "Save documents" would assign A's PDFs to B.
 *
 * Usage:
 *   const sequence = createRequestSequence();
 *   const ticket = sequence.begin(state.itemId);   // before the request
 *   const detail = await request(...);
 *   if (!sequence.isCurrent(ticket, state.itemId)) return;  // stale: ignore
 *   state.detail = detail;
 *
 * Call `sequence.invalidate()` when the page is opened again, so responses of
 * the earlier visit are ignored even for the same item.
 */

/**
 * Create a new, independent request sequence.
 *
 * @returns {{begin: (key: string|null) => {id: number, key: string|null},
 *            isCurrent: (ticket: {id: number, key: string|null}, key: string|null) => boolean,
 *            invalidate: () => void}}
 *   `begin` returns a ticket for a request about `key`; `isCurrent` is true
 *   only for the most recently started request when `key` is still the open
 *   one; `invalidate` makes every earlier ticket stale.
 */
export function createRequestSequence() {
  let latestId = 0;

  return {
    begin(key) {
      latestId += 1;
      return { id: latestId, key };
    },
    isCurrent(ticket, key) {
      return Boolean(ticket) && ticket.id === latestId && ticket.key === key;
    },
    invalidate() {
      latestId += 1;
    }
  };
}
