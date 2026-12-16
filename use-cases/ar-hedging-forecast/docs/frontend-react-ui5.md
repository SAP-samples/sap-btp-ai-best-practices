# Frontend: React + UI5 Web Components for React

## What it is

The `ui/` application is a React 19 + TypeScript single-page app built with Vite,
[UI5 Web Components for React](https://ui5.github.io/webcomponents-react/v2/?path=/docs/getting-started--docs)
(v2), Recharts, and `@a2ui/react`. It renders the **AR Cash Forecast & Hedging Workbench** inside a
Fiori `NavigationLayout` (`ShellBar` + `SideNavigation`), with role-dedicated views for
**Business Partner**, **Hedge Manager**, and **Auditor**, forecast-vs-actual charts, Excel
import/export, forecast run controls, and the lazy-loaded Joule chat assistant panel
(`src/assistant/`, see [ai-chat-assistant.md](ai-chat-assistant.md)).

---

## Inputs and Outputs

| Input | Where | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | `ui/.env` locally (`http://127.0.0.1:8000`); set to `""` by `deploy.sh` at build time | Backend base URL. Empty string `""` switches the HTTP client to same-origin `/api/*` requests through `approuter/`. |

Output: a static production bundle in `ui/dist/`, built locally by `deploy.sh` and copied into
`approuter/resources/` so the SAP Application Router serves the UI on Cloud Foundry.

---

## Related Files

```text
ui/
├── index.html                           # <div id="root"> + module entrypoint
├── vite.config.ts                       # React plugin + preview.allowedHosts
├── tsconfig.json                        # strict TypeScript config
├── scripts/create-page.js               # page scaffolding script
├── tests/                               # Node test runner unit tests (*.test.ts)
└── src/
    ├── main.tsx                         # UI5 assets/icons, ThemeProvider, BrowserRouter, providers
    ├── App.tsx                          # NavigationLayout: ShellBar, SideNavigation, Routes, Joule panel
    ├── routes.tsx                       # role-scoped route registry (2 nav pages per role + subroutes)
    ├── state/
    │   ├── UserSessionContext.tsx       # GET /api/me, role switching, company codes, cycles, notifications
    │   ├── AppUiContext.tsx             # side nav collapsed, UI5 theme, assistantOpen
    │   ├── useReportingCurrency.ts      # session reporting currency state
    │   └── useChartReportingCurrency.ts # per-chart reporting currency switch
    ├── services/
    │   ├── api.ts                       # request(), CSRF token fetch/retry, 401 logout, role/company headers
    │   └── workbenchApi.ts              # typed workbench endpoint wrappers
    ├── components/                      # charts, drilldown dialog, AI guidance card, currency switches, SubmissionLinesTable (BP/HM table),
    │                                    # WorkbenchPage (shared DynamicPage layout), AiLabel, DataSourceButton, RiskAlertsTable
    ├── pages/
    │   ├── bp/                          # BpSubmissionPage, BpCurrencyReviewPage (ObjectPage), BpMonitoringPage
    │   ├── hm/                          # HmMonitoringPage, HmConsolidationPage
    │   ├── auditor/                     # AuditorOversightPage, AuditorAuditPage
    │   ├── shared/                      # NotificationsPage
    │   └── NotFoundPage.tsx
    ├── utils/                           # formatting, reporting currency, customer name decoration, charts
    └── assistant/                       # lazy-loaded Joule chat assistant panel (see ai-chat-assistant.md)
```

---

## Key Concepts

### Role-Dedicated Route Registry (`src/routes.tsx`)

Every page is declared in `routes` with its allowed `roles` (`business_partner`, `hedge_manager`,
`auditor`) and `navVisible` flag:

- **Business Partner**: `/bp/submission`, `/bp/monitoring` (plus `/bp/notifications`)
- **Hedge Manager**: `/hm/monitoring`, `/hm/consolidation` (plus `/hm/consolidation/:companyCode`, `/hm/notifications`)
- **Auditor**: `/auditor/oversight`, `/auditor/audit`

`App.tsx` renders only the `SideNavigationItem`s allowed for `activeRole` (`navRoutesForRole`) and
automatically redirects to `DEFAULT_ROUTE_BY_ROLE[activeRole]` whenever the active role changes or
a user navigates to a route outside their role (`isPathAllowedForRole`). Pages use `React.lazy` so
each route—and the Joule `AssistantPanel`—is code-split into its own chunk.

### Session, Auth & HTTP Client (`src/services/api.ts`, `src/state/UserSessionContext.tsx`)

- On startup, `UserSessionProvider` calls `GET /api/me` to fetch the caller's identity, granted
  roles, `active_role`, `company_codes`, `auth_mode`, `can_switch_role`, and `reporting_currency`.
- When `VITE_API_BASE_URL === ""` (behind `approuter/`), `api.ts` automatically fetches an
  `X-CSRF-Token` via `GET /api/me` before mutating requests (`POST`, `PUT`, `PATCH`, `DELETE`) and
  redirects to `/do/logout` on `401` session expiry.
- Multi-role XSUAA users and `local`/`public` demo users send `X-Active-Role` / `X-Demo-Role`;
  multi-entity Business Partners send the active company code in `X-Company-Code`.

### Shared UI State (`src/state/AppUiContext.tsx`)

```tsx
const { sideNavCollapsed, toggleSideNav, theme, setTheme, assistantOpen, setAssistantOpen } = useAppUi();
```

Supported UI5 themes (`SUPPORTED_THEMES`): `sap_horizon`, `sap_horizon_dark`, `sap_horizon_hcb`,
`sap_horizon_hcw`.

### Page layouts and colours

All pages use SAP page layouts ([ui-presentation-refresh.md](ui-presentation-refresh.md)):

- `components/WorkbenchPage.tsx` wraps the SAP `DynamicPage`: title bar (title, subtitle,
  status, actions), collapsible header (scope filters and KPI tiles), content, optional
  floating footer. Rule: actions in the title bar, scope filters in the header.
- The currency review page uses the SAP `ObjectPage`.
- These layouts scroll by themselves: their routes are flagged `floorplan: true` in
  `routes.tsx`, and `App.tsx` then removes the shell padding and scrollbar
  (`.content--floorplan`).
- Colours: never a hex code. Use the `--app-*` variables defined at the top of `style.css`;
  each points to an SAP theme variable, so the four themes work.
- AI output carries the `AiLabel` marker; AI numbers can get a `DataSourceButton` built from
  `utils/dataSources.ts`.

### Icons (`src/main.tsx`)

`main.tsx` registers all icons of `@ui5/webcomponents-icons`, `@ui5/webcomponents-icons-tnt`, and
`@ui5/webcomponents-icons-business-suite` because icon names come dynamically from the route
registry and agent-generated A2UI surfaces.

---

## Cloud Foundry Deployment Note

The React UI is **built on the deploying machine, not on Cloud Foundry** (`vite build` requires more
memory than the 256M Node.js container). `deploy.sh`:

1. Runs `npm ci` (or `npm install`) and `VITE_API_BASE_URL="" npm run build` inside `ui/`.
2. Copies `ui/dist` into `approuter/resources/`.
3. Pushes `ar-cash-forecast-ui` (`manifest.yaml`) or `ar-cash-forecast-public-ui`
   (`manifest-public.yaml`), where `@sap/approuter` (`approuter/start.js`) serves static assets,
   handles SPA history fallback, and proxies `/api/*` to the backend.

---

## How to Test

```bash
cd ui
npm install
npm test              # runs TypeScript check (tsc -b) + node --test tests/*.test.ts
npm run build         # production build -> ui/dist/
npm run dev           # http://127.0.0.1:5173 (run FastAPI backend on :8000 in parallel)
```
