/**
 * Application entry point.
 *
 * Load order matters:
 * 1. UI5 assets (themes, i18n) so `setTheme` can switch to any supported theme.
 * 2. Icon collections. All icons are registered because icon names can be chosen
 *    at runtime (route registry, agent-generated A2UI surfaces), so they cannot be
 *    imported one by one at build time.
 * 3. Global styles, then the React tree.
 */
import "@ui5/webcomponents-react/dist/Assets.js";
import "@ui5/webcomponents-icons/dist/AllIcons.js";
import "@ui5/webcomponents-icons-tnt/dist/AllIcons.js";
import "@ui5/webcomponents-icons-business-suite/dist/AllIcons.js";
import "./style.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import { ThemeProvider } from "@ui5/webcomponents-react";

import App from "./App";
import { AppUiProvider } from "./state/AppUiContext";
import { UserSessionProvider } from "./state/UserSessionContext";

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    {/* ThemeProvider is required by UI5 Web Components for React (theming + CSS vars) */}
    <ThemeProvider>
      <BrowserRouter>
        {/* Signed-in user identity (GET /api/me) and 401 session-expiry tracking */}
        <UserSessionProvider>
          {/* Shared UI state (side nav, theme, assistant panel) used by the shell and the AI agent */}
          <AppUiProvider>
            <App />
          </AppUiProvider>
        </UserSessionProvider>
      </BrowserRouter>
    </ThemeProvider>
  </StrictMode>
);
