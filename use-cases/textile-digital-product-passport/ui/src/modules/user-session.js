/**
 * Signed-in user display, Sign Out and session-expiry banner for the shell bar.
 *
 * - Reads the caller from `GET /api/me` (docs/user-authentication.md) and
 *   shows the initials on the shell-bar avatar with the full name as tooltip.
 * - Shows "Sign Out" only when the deployment signs users in
 *   (`sign_in_required: true`, the private XSUAA deployment). It navigates to
 *   the Application Router logout endpoint, which ends the BTP session and
 *   redirects to /logout.html. The public showcase and local development
 *   (`AUTH_MODE=public` / `local`) have no session to end.
 * - Shows a banner, outside the page container the router re-renders, when
 *   any API call answers 401 (session expired), with a reload action that
 *   sends the user through sign-in again.
 */

import "@ui5/webcomponents/dist/MessageStrip.js";

import { LOGOUT_PATH, onSessionExpired } from "../services/api-client.js";
import { getCurrentUser } from "../services/api.js";

/**
 * Return up to two initials for an avatar.
 *
 * @param {string} name Display name, email or logon name.
 * @returns {string} Upper-case initials, e.g. "JD" for "Jane Doe".
 */
export function initialsOf(name) {
  const words = String(name || "")
    .replace(/@.*$/, "")
    .split(/[\s._-]+/)
    .filter(Boolean);
  return words
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join("");
}

/**
 * Show the session-expired banner.
 *
 * @param {Document} doc Document holding the banner element.
 */
function showSessionExpired(doc) {
  const banner = doc.getElementById("session-expired");
  // Inline style, not the hidden attribute: the UI5 element's own :host
  // display rule would override [hidden].
  if (banner) banner.style.display = "";
}

/**
 * Wire the user display, Sign Out and the session banner.
 *
 * Failures never block the application: without `/api/me` the avatar keeps
 * its default icon and Sign Out stays hidden.
 *
 * @param {Document} [doc] Document to update (tests pass a fake).
 * @returns {Promise<void>}
 */
export async function initUserSession(doc = document) {
  onSessionExpired(() => showSessionExpired(doc));
  doc.getElementById("session-reload")?.addEventListener("click", (event) => {
    event.preventDefault();
    window.location.reload();
  });

  let user;
  try {
    user = await getCurrentUser();
  } catch (error) {
    console.warn("Signed-in user unavailable:", error.message);
    return;
  }

  const avatar = doc.getElementById("user-avatar");
  if (avatar) {
    const initials = initialsOf(user.display_name || user.user_id);
    if (initials) avatar.setAttribute("initials", initials);
    avatar.setAttribute("accessible-name", user.display_name || user.user_id);
    avatar.title = user.display_name || user.user_id;
  }

  const shellbar = doc.getElementById("shellbar");
  if (shellbar && user.sign_in_required) {
    // Created only here: a shell-bar item cannot be hidden reliably, and the
    // public / local deployments must not offer Sign Out at all.
    const signOut = doc.createElement("ui5-shellbar-item");
    signOut.id = "sign-out";
    signOut.setAttribute("icon", "log");
    signOut.setAttribute("text", "Sign Out");
    signOut.addEventListener("click", () => {
      window.location.assign(LOGOUT_PATH);
    });
    shellbar.appendChild(signOut);
  }
}
