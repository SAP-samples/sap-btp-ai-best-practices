/**
 * Signed-in user display, Sign Out and session-expiry banner.
 *
 * In the private deployment the SAP Application Router signs the user in
 * (XSUAA) before the page loads. This module:
 *   - loads the identity from `GET /api/me` and shows it on the shell bar
 *     avatar (initials + tooltip),
 *   - shows a "Sign Out" shell bar item that opens the approuter logout
 *     endpoint `/do/logout` (only when `sign_in_required` is true, so local
 *     development and the public showcase have no Sign Out),
 *   - shows a banner above the page content when any API call answers 401
 *     (session expired), with a reload hint. The banner lives outside the
 *     router container, so page navigation never removes it.
 *
 * Usage (from main.js):
 *   import { initSession } from "./modules/session.js";
 *   await initSession();
 */
import "@ui5/webcomponents/dist/MessageStrip.js";

import { LOGOUT_PATH, fetchCurrentUser, onSessionExpired } from "../services/api.js";

/**
 * Build up to two initials from a display name ("Jane Doe" -> "JD").
 *
 * @param {string} name Display name, email or user id.
 * @returns {string} Upper-case initials, or "" when none can be derived.
 */
export function initialsFor(name) {
  const words = String(name || "")
    .split("@")[0]
    .split(/[\s._-]+/)
    .filter(Boolean);
  return words
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join("");
}

/**
 * Show the signed-in user on the shell bar avatar.
 *
 * @param {{ display_name?: string, user_id?: string }} user Identity from `/api/me`.
 */
function renderUser(user) {
  const avatar = document.querySelector("ui5-shellbar ui5-avatar[slot='profile']");
  if (!avatar) return;
  const name = user.display_name || user.user_id || "";
  const initials = initialsFor(name);
  avatar.replaceChildren();
  if (initials) {
    avatar.setAttribute("initials", initials);
  }
  avatar.setAttribute("accessible-name", name);
  avatar.setAttribute("tooltip", name);
}

/**
 * Add the "Sign Out" shell bar item that ends the BTP session.
 */
function renderSignOut() {
  const shellbar = document.querySelector("ui5-shellbar");
  if (!shellbar || shellbar.querySelector("#signOutItem")) return;
  const item = document.createElement("ui5-shellbar-item");
  item.id = "signOutItem";
  item.setAttribute("icon", "log");
  item.setAttribute("text", "Sign Out");
  item.addEventListener("click", () => {
    window.location.assign(LOGOUT_PATH);
  });
  shellbar.appendChild(item);
}

/**
 * Show the session-expired banner once (outside the router container).
 */
function showSessionExpiredBanner() {
  const banner = document.getElementById("sessionExpiredBanner");
  if (banner) {
    banner.hidden = false;
  }
}

/**
 * Initialize identity display, Sign Out and the 401 banner.
 *
 * Failures are logged and never block the application start.
 *
 * @returns {Promise<void>} Resolves when the identity has been rendered (or failed).
 */
export async function initSession() {
  onSessionExpired(showSessionExpiredBanner);
  try {
    const user = await fetchCurrentUser();
    renderUser(user || {});
    if (user?.sign_in_required) {
      renderSignOut();
    }
  } catch (error) {
    console.error("Could not load the signed-in user:", error);
  }
}
