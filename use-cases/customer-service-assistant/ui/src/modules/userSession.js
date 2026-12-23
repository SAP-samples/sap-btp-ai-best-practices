/**
 * Signed-in user display, Sign Out and session-expiry banner.
 *
 * - Reads `GET /api/me` once at start-up and shows the user's initials and
 *   name on the shell bar avatar.
 * - When sign-in is active (`sign_in_required: true`, XSUAA deployment), adds
 *   a "Sign Out" shell bar item that opens the approuter logout endpoint
 *   (`/do/logout`), which ends the BTP session and shows `/logout.html`.
 * - Whenever an API call returns 401 (session expired), shows a banner
 *   outside the page container (the router re-renders `.content`, so the
 *   banner would otherwise disappear) with a button that reloads the page and
 *   signs the user in again.
 *
 * See README.md#user-sign-in.
 */
import { LOGOUT_PATH, onSessionExpired, request } from "../services/api.js";

/**
 * Build up to two initials from a display name.
 *
 * @param {string} name Display name, email or logon name.
 * @returns {string} Upper-case initials, for example "JD".
 */
export function initialsFor(name) {
  const words = String(name || "")
    .split(/[\s.@_-]+/)
    .filter(Boolean);
  return words
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join("");
}

/**
 * Show the session-expired banner (idempotent).
 */
function showSessionExpiredBanner() {
  const banner = document.getElementById("session-banner");
  if (banner) {
    banner.hidden = false;
  }
}

/**
 * Show the user on the shell bar and add Sign Out when sign-in is active.
 *
 * @param {{ display_name: string, sign_in_required: boolean }} user Response of GET /api/me.
 */
function renderUser(user) {
  const avatar = document.querySelector("ui5-shellbar ui5-avatar[slot='profile']");
  if (avatar) {
    avatar.replaceChildren();
    avatar.setAttribute("initials", initialsFor(user.display_name) || "U");
    avatar.setAttribute("tooltip", user.display_name);
    avatar.setAttribute("accessible-name", `Signed in as ${user.display_name}`);
  }
  const shellbar = document.querySelector("ui5-shellbar");
  if (shellbar && user.sign_in_required && !document.getElementById("sign-out-item")) {
    const signOut = document.createElement("ui5-shellbar-item");
    signOut.id = "sign-out-item";
    signOut.setAttribute("icon", "log");
    signOut.setAttribute("text", "Sign Out");
    signOut.addEventListener("click", () => {
      window.location.assign(LOGOUT_PATH);
    });
    shellbar.appendChild(signOut);
  }
}

/**
 * Wire the session banner and load the current user.
 *
 * @returns {Promise<void>} Resolves once the user is shown (errors are logged, not thrown).
 */
export async function initUserSession() {
  onSessionExpired(showSessionExpiredBanner);
  document.getElementById("session-banner-reload")?.addEventListener("click", () => {
    window.location.reload();
  });
  try {
    renderUser(await request("/api/me"));
  } catch (error) {
    console.error("Could not load the signed-in user:", error);
  }
}
