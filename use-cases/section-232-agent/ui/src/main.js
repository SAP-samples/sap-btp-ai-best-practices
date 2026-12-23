import "@ui5/webcomponents-icons/dist/AllIcons.js";
import "@ui5/webcomponents-icons-tnt/dist/AllIcons.js";
import "@ui5/webcomponents-icons-business-suite/dist/AllIcons.js";

/* ShellBar */
import "@ui5/webcomponents/dist/Avatar.js";
import "@ui5/webcomponents/dist/Button.js";
import "@ui5/webcomponents/dist/ToggleButton.js";

import "@ui5/webcomponents-fiori/dist/ShellBar.js";
import "@ui5/webcomponents-fiori/dist/ShellBarItem.js";
import "@ui5/webcomponents-fiori/dist/ShellBarSearch.js";
import "@ui5/webcomponents-fiori/dist/ShellBarBranding.js";

/* Navigation Layout */
import "@ui5/webcomponents/dist/Text.js";
import "@ui5/webcomponents/dist/Title.js";

import "@ui5/webcomponents-fiori/dist/NavigationLayout.js";
import "@ui5/webcomponents-fiori/dist/SideNavigation.js";
import "@ui5/webcomponents-fiori/dist/SideNavigationGroup.js";
import "@ui5/webcomponents-fiori/dist/SideNavigationItem.js";
import "@ui5/webcomponents-fiori/dist/SideNavigationSubItem.js";

/* Core UI5 components used across multiple pages */
import "@ui5/webcomponents/dist/Icon.js";

/* App Modules */
import { handleNavigation } from "./modules/navigation.js";
import { pageRouter } from "./modules/router.js";
import { initSession } from "./modules/session.js";
import { afterRenderFrame } from "./utils/render.js";

document.addEventListener("DOMContentLoaded", async () => {
  try {
    await pageRouter.init(".content");
    handleNavigation();
    // Identity, Sign Out and the session-expired banner (not awaited before routing).
    initSession();
    await afterRenderFrame(2);

    const app = document.getElementById("app");
    if (app) {
      app.classList.add("ready");
    }

    console.log("✅ Application ready");
  } catch (error) {
    console.error("❌ Error initializing application:", error);

    const app = document.getElementById("app");
    if (app) {
      app.classList.add("ready");
    }
  }
});
