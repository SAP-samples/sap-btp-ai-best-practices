import "@ui5/webcomponents-icons/dist/AllIcons.js";
import "@ui5/webcomponents-icons-tnt/dist/AllIcons.js";
import "@ui5/webcomponents-icons-business-suite/dist/AllIcons.js";

import "@ui5/webcomponents/dist/Icon.js";
import "@ui5/webcomponents/dist/MessageStrip.js";

import { pageRouter } from "./modules/router.js";
import { onSessionExpired, request } from "./services/api.js";

/**
 * Show the session-expired banner. Called when any API call returns 401,
 * which happens after the approuter session times out (SESSION_TIMEOUT).
 */
function showSessionExpiredBanner() {
  const banner = document.getElementById("session-expired-banner");
  if (banner) {
    banner.hidden = false;
  }
}

/**
 * Load the signed-in user from GET /api/me and show it in the side navigation.
 * "Sign Out" is only shown when users sign in through XSUAA (not in local or
 * public mode, where /api/me reports sign_in_required=false).
 *
 * @returns {Promise<void>} Resolves when the user area is updated (or on failure).
 */
async function loadSignedInUser() {
  try {
    const user = await request("/api/me");
    const area = document.getElementById("side-nav-user");
    const name = document.getElementById("side-nav-user-name");
    const signOut = document.getElementById("side-nav-signout");
    if (!area || !name) return;
    name.textContent = user.display_name || user.user_id || "";
    if (signOut) {
      signOut.hidden = !user.sign_in_required;
    }
    area.hidden = false;
  } catch (error) {
    // A 401 already shows the banner; other errors leave the user area hidden.
    console.warn("Could not load the signed-in user:", error.message);
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  onSessionExpired(showSessionExpiredBanner);
  try {
    window.pageRouter = pageRouter;

    await pageRouter.init(".content");

    await new Promise((resolve) => setTimeout(resolve, 100));

    const app = document.getElementById("app");
    if (app) {
      app.classList.add("ready");
    }

    loadSignedInUser();
    console.log("Application ready");
  } catch (error) {
    console.error("Error initializing application:", error);

    const app = document.getElementById("app");
    if (app) {
      app.classList.add("ready");
    }
  }
});
