/**
 * Signed-in user header and session-expiry banner.
 *
 * On start the module calls `GET /api/me` (see docs/user-authentication.md):
 * - shows the user's initials on the shellbar avatar and the full name as its
 *   tooltip,
 * - shows the "Sign Out" shellbar item only when sign-in is active
 *   (`sign_in_required: true`, private XSUAA deployment). Sign Out navigates
 *   to the Application Router logout endpoint `/do/logout`.
 * - shows a banner whenever an API call answers 401 (the approuter session
 *   expired). The banner lives outside `.content`, so page changes of the
 *   client-side router never remove it.
 *
 * Usage (src/main.js):
 *   import { initUserSession } from "./modules/user-session.js";
 *   initUserSession();
 */

import { LOGOUT_PATH, onSessionExpired, request } from "../services/api.js";

/**
 * Build up to two initials from a display name ("Jane Doe" -> "JD").
 *
 * @param {string} displayName Full name, email or logon name.
 * @returns {string} Upper-case initials, or "" when nothing usable is given.
 */
export function initialsFor(displayName) {
  const base = String(displayName || "").split("@")[0];
  const parts = base.split(/[\s._-]+/).filter(Boolean);
  return parts
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("");
}

/**
 * Show the signed-in user on the shellbar.
 *
 * @param {{ display_name: string, sign_in_required: boolean }} me Response of GET /api/me.
 * @returns {void}
 */
function renderUser(me) {
  const avatar = document.getElementById("user-avatar");
  if (avatar) {
    const initials = initialsFor(me.display_name);
    if (initials) {
      // ui5-avatar draws "icon" in preference to "initials": drop the placeholder icon.
      avatar.removeAttribute("icon");
      avatar.setAttribute("initials", initials);
    }
    avatar.setAttribute("tooltip", me.display_name);
    avatar.setAttribute("accessible-name", `Signed in as ${me.display_name}`);
  }

  const shellbar = document.getElementById("app-shellbar");
  if (shellbar && me.sign_in_required && !document.getElementById("sign-out-item")) {
    // Created only with sign-in (private build); the public build has no session to end.
    const signOut = document.createElement("ui5-shellbar-item");
    signOut.id = "sign-out-item";
    signOut.setAttribute("icon", "log");
    signOut.setAttribute("text", "Sign Out");
    signOut.addEventListener("click", () => {
      // Full page navigation: the approuter ends the session and shows logout.html.
      window.location.assign(LOGOUT_PATH);
    });
    shellbar.appendChild(signOut);
  }
}

/**
 * Show the "session expired" banner (idempotent).
 *
 * @returns {void}
 */
function showSessionExpiredBanner() {
  const banner = document.getElementById("session-expired-banner");
  if (banner) banner.hidden = false;
}

/**
 * Load the user header and register the session-expiry banner.
 *
 * Errors are logged and never block the application start.
 *
 * @returns {Promise<void>} Resolves when the header has been rendered (or failed).
 */
export async function initUserSession() {
  onSessionExpired(showSessionExpiredBanner);
  try {
    const me = await request("/api/me");
    renderUser(me);
  } catch (error) {
    console.error("Could not load the signed-in user:", error);
  }
}
