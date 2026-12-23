/**
 * Signed-in user in the shell bar, Sign Out, and the session-expired banner.
 *
 * - `GET /api/me` (see docs/user-authentication.md) tells the UI who is
 *   signed in and whether sign-in is active (`sign_in_required`). Only then
 *   (private deployment behind the SAP Application Router) does the shell bar
 *   show a profile avatar whose popover holds the user's name and Sign Out.
 *   Local development (`AUTH_MODE=local`) and the public showcase show none.
 * - Sign Out navigates to the approuter logout endpoint (`/do/logout`), which
 *   ends the BTP session and redirects to `/logout.html`.
 * - Any API call answered with 401 shows one banner above the page content
 *   (outside the router outlet, so page renders never remove it) asking the
 *   user to reload and sign in again.
 *
 * Usage (from main.js):
 *   mountUserSession(document.querySelector("#app"));
 */
import "@ui5/webcomponents/dist/Avatar.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/MessageStrip.js";
import "@ui5/webcomponents/dist/Popover.js";
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Title.js";

import { LOGOUT_PATH, getCurrentUser, onSessionExpired } from "../services/api.js";

/**
 * Return up to two initials for the avatar.
 *
 * @param {string} name Display name, email or logon name.
 * @returns {string} Upper-case initials, e.g. "JD"; "?" when empty.
 */
export function initialsFor(name) {
  const words = String(name || "")
    .replace(/@.*$/, "")
    .split(/[\s._-]+/)
    .filter(Boolean);
  const letters = words.slice(0, 2).map((word) => word[0].toUpperCase());
  return letters.join("") || "?";
}

/**
 * Show the session-expired banner once (idempotent).
 *
 * @param {HTMLElement} banner Banner container placed outside the router outlet.
 */
export function showSessionExpired(banner) {
  if (!banner || banner.dataset.shown === "true") return;
  banner.dataset.shown = "true";
  banner.hidden = false;
  banner.replaceChildren();
  const strip = document.createElement("ui5-message-strip");
  strip.setAttribute("design", "Negative");
  strip.setAttribute("hide-close-button", "");
  strip.textContent = "Your session has expired. Reload the page to sign in again. ";
  const reload = document.createElement("ui5-button");
  reload.setAttribute("design", "Transparent");
  reload.textContent = "Reload";
  reload.addEventListener("click", () => window.location.reload());
  strip.append(reload);
  banner.append(strip);
}

/**
 * Build the profile popover with the user's name and the Sign Out button.
 *
 * @param {{ display_name: string, email?: string | null }} user Identity from `/api/me`.
 * @param {(path: string) => void} navigate Navigation function (tests inject one).
 * @returns {HTMLElement} The `ui5-popover` element.
 */
export function buildProfilePopover(user, navigate) {
  const popover = document.createElement("ui5-popover");
  popover.id = "user-profile-popover";
  popover.setAttribute("placement", "Bottom");
  popover.setAttribute("accessible-name", "Signed-in user");
  const body = document.createElement("div");
  body.className = "user-profile";
  const title = document.createElement("ui5-title");
  title.setAttribute("level", "H5");
  title.textContent = user.display_name;
  body.append(title);
  if (user.email && user.email !== user.display_name) {
    const email = document.createElement("ui5-text");
    email.textContent = user.email;
    body.append(email);
  }
  const signOut = document.createElement("ui5-button");
  signOut.id = "sign-out-button";
  signOut.setAttribute("icon", "log");
  signOut.textContent = "Sign Out";
  // A full page navigation (not the client-side router) so the approuter ends the session.
  signOut.addEventListener("click", () => navigate(LOGOUT_PATH));
  body.append(signOut);
  popover.append(body);
  return popover;
}

/**
 * Add the profile avatar and popover to the shell bar for a signed-in user.
 *
 * @param {HTMLElement} shellbar The `ui5-shellbar` element.
 * @param {{ display_name: string, email?: string | null }} user Identity from `/api/me`.
 * @param {(path: string) => void} [navigate] Navigation function.
 */
export function renderSignedInUser(shellbar, user, navigate = (path) => window.location.assign(path)) {
  const avatar = document.createElement("ui5-avatar");
  avatar.setAttribute("slot", "profile");
  avatar.setAttribute("initials", initialsFor(user.display_name));
  avatar.setAttribute("accessible-name", `Signed in as ${user.display_name}`);
  shellbar.append(avatar);
  const popover = buildProfilePopover(user, navigate);
  document.body.append(popover);
  shellbar.addEventListener("profile-click", (event) => {
    popover.opener = event.detail?.targetRef || avatar;
    popover.open = !popover.open;
  });
}

/**
 * Wire the session banner and, when sign-in is active, the profile menu.
 *
 * Failures of `GET /api/me` are not fatal: a 401 already shows the banner,
 * other errors only skip the profile menu.
 *
 * @param {HTMLElement | null} appRoot The `#app` element of index.html.
 * @returns {Promise<void>} Resolves once the identity request finished.
 */
export async function mountUserSession(appRoot) {
  const banner = appRoot?.querySelector("#session-banner");
  onSessionExpired(() => showSessionExpired(banner));
  const shellbar = appRoot?.querySelector("ui5-shellbar");
  if (!shellbar) return;
  try {
    const user = await getCurrentUser();
    if (user?.sign_in_required) renderSignedInUser(shellbar, user);
  } catch (error) {
    if (error?.status !== 401) console.warn("Signed-in user unavailable:", error?.code || error);
  }
}
