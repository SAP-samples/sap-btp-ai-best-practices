/**
 * Role-dedicated route registry: exactly 2 side-navigation pages per business role
 * (plus the Hedge Manager entity consolidation detail subroute).
 */
import { lazy, type ComponentType, type LazyExoticComponent } from "react";
import { matchPath } from "react-router";

import type { AppRole } from "./types/workbench";

export interface AppRoute {
  path: string;
  title: string;
  icon: string;
  roles: AppRole[];
  navVisible?: boolean;
  /**
   * True when the page uses an SAP page layout (ObjectPage / DynamicPage) that scrolls by
   * itself: the shell then removes its content padding and scrolling for this route
   * (see `.content--floorplan` in style.css).
   */
  floorplan?: boolean;
  Component: LazyExoticComponent<ComponentType>;
}

const BpSubmissionPage = lazy(() => import("./pages/bp/BpSubmissionPage"));
const BpCurrencyReviewPage = lazy(() => import("./pages/bp/BpCurrencyReviewPage"));
const BpMonitoringPage = lazy(() => import("./pages/bp/BpMonitoringPage"));
const HmMonitoringPage = lazy(() => import("./pages/hm/HmMonitoringPage"));
const HmConsolidationPage = lazy(() => import("./pages/hm/HmConsolidationPage"));
const AuditorOversightPage = lazy(() => import("./pages/auditor/AuditorOversightPage"));
const AuditorAuditPage = lazy(() => import("./pages/auditor/AuditorAuditPage"));
const NotificationsPage = lazy(() => import("./pages/shared/NotificationsPage"));

export const routes: AppRoute[] = [
  // Business Partner (2 dedicated views)
  {
    path: "/bp/submission",
    title: "Forecast Submission",
    icon: "form",
    roles: ["business_partner"],
    navVisible: true,
    floorplan: true,
    Component: BpSubmissionPage
  },
  {
    path: "/bp/review/:currency",
    title: "Currency Review",
    icon: "drill-down",
    roles: ["business_partner"],
    navVisible: false,
    floorplan: true,
    Component: BpCurrencyReviewPage
  },
  {
    path: "/bp/monitoring",
    title: "My Monitoring",
    icon: "monitor-payments",
    roles: ["business_partner"],
    navVisible: true,
    floorplan: true,
    Component: BpMonitoringPage
  },
  {
    path: "/bp/notifications",
    title: "Notifications",
    icon: "bell",
    roles: ["business_partner"],
    navVisible: false,
    floorplan: true,
    Component: NotificationsPage
  },

  // Hedge Manager (2 dedicated nav views + entity detail & notifications subroutes)
  {
    path: "/hm/monitoring",
    title: "Monitoring & Alerts",
    icon: "monitor-payments",
    roles: ["hedge_manager"],
    navVisible: true,
    floorplan: true,
    Component: HmMonitoringPage
  },
  {
    path: "/hm/consolidation",
    title: "Consolidation & Approval",
    floorplan: true,
    icon: "combine",
    roles: ["hedge_manager"],
    navVisible: true,
    Component: HmConsolidationPage
  },
  {
    path: "/hm/consolidation/:companyCode",
    title: "Submission Detail",
    floorplan: true,
    icon: "combine",
    roles: ["hedge_manager"],
    navVisible: false,
    Component: HmConsolidationPage
  },
  {
    path: "/hm/notifications",
    title: "Notifications",
    icon: "bell",
    roles: ["hedge_manager"],
    navVisible: false,
    floorplan: true,
    Component: NotificationsPage
  },

  // Auditor (2 dedicated read-only views)
  {
    path: "/auditor/oversight",
    title: "Oversight & Accuracy",
    icon: "target-group",
    roles: ["auditor"],
    navVisible: true,
    floorplan: true,
    Component: AuditorOversightPage
  },
  {
    path: "/auditor/audit",
    title: "Audit Trail & Runs",
    icon: "history",
    roles: ["auditor"],
    navVisible: true,
    floorplan: true,
    Component: AuditorAuditPage
  }
];

export const DEFAULT_PATH = "/bp/submission";

export const DEFAULT_ROUTE_BY_ROLE: Record<AppRole, string> = {
  business_partner: "/bp/submission",
  hedge_manager: "/hm/monitoring",
  auditor: "/auditor/oversight"
};

export function navRoutesForRole(role: AppRole): AppRoute[] {
  return routes.filter((r) => r.navVisible && r.roles.includes(role));
}

export function isPathAllowedForRole(pathname: string, role: AppRole): boolean {
  if (role === "business_partner") return pathname.startsWith("/bp/");
  if (role === "hedge_manager") return pathname.startsWith("/hm/");
  if (role === "auditor") return pathname.startsWith("/auditor/");
  return false;
}

/**
 * True when the route at `pathname` uses an SAP page layout that scrolls by itself
 * (AppRoute.floorplan), so the shell must not add padding or a scrollbar around it.
 *
 * @param pathname current location path, e.g. "/bp/review/CHF".
 * @returns whether the matching route is flagged `floorplan`.
 */
export function isFloorplanPath(pathname: string): boolean {
  return routes.some((r) => r.floorplan && matchPath({ path: r.path, end: true }, pathname) !== null);
}
