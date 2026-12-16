/**
 * Shared page layout of the workbench: the SAP DynamicPage with our defaults.
 *
 * - Title bar (DynamicPageTitle): page title, subtitle, status badge and the page's main
 *   action buttons. When the user scrolls down, the title shrinks and the subtitle is
 *   replaced by a short one-line summary (`snappedSummary`).
 * - Header (DynamicPageHeader): the KPI tiles. It collapses on scroll and can be expanded
 *   again with the arrow under the title.
 * - Content: everything else (messages, tables, charts, dialogs).
 * - Optional floating footer bar (`footer`).
 *
 * Pages that use it are flagged `floorplan: true` in routes.tsx, so the shell does not add
 * its own padding or scrollbar: the DynamicPage scrolls by itself.
 */
import type { ReactNode } from "react";
import { DynamicPage, DynamicPageHeader, DynamicPageTitle, Title } from "@ui5/webcomponents-react";

interface WorkbenchPageProps {
  /** Page title, e.g. "Forecast Submission — <company code> (BG <business group>)" (text or inline JSX). */
  title: ReactNode;
  /** Line under the title (cycle, cut-off, ...). Hidden when the header collapses. */
  subtitle?: ReactNode;
  /** Short summary shown under the title when the header is collapsed. Defaults to `subtitle`. */
  snappedSummary?: ReactNode;
  /** Content above the title, e.g. a "Back to ..." button. */
  breadcrumbs?: ReactNode;
  /** Status shown next to the title, e.g. an ObjectStatus. */
  status?: ReactNode;
  /** Main page actions, shown on the right of the title bar. */
  actions?: ReactNode;
  /** KPI tiles (KpiCard elements) shown in the collapsible header. */
  kpis?: ReactNode;
  /** Optional content placed in the header above the KPIs (e.g. a scope switch). */
  headerExtra?: ReactNode;
  /** Optional floating footer (a UI5 Bar with design="FloatingFooter"). */
  footer?: ReactNode;
  /** Page content. */
  children: ReactNode;
  /** True for pages with wide tables: the content uses the full width (no centred maximum). */
  wide?: boolean;
  /** Extra class for page-specific layout. */
  className?: string;
}

/**
 * Renders a workbench page on the SAP DynamicPage.
 *
 * @param props see WorkbenchPageProps.
 * @returns the page element.
 */
export function WorkbenchPage({
  title,
  subtitle,
  snappedSummary,
  breadcrumbs,
  status,
  actions,
  kpis,
  headerExtra,
  footer,
  children,
  wide = false,
  className
}: WorkbenchPageProps) {
  const hasHeader = Boolean(kpis || headerExtra);
  return (
    <DynamicPage
      className={`workbench-page${className ? ` ${className}` : ""}`}
      hidePinButton
      showFooter={Boolean(footer)}
      titleArea={
        <DynamicPageTitle
          heading={
            <Title level="H2" size="H3" wrappingType="Normal">
              {title}
            </Title>
          }
          snappedHeading={
            <Title level="H2" size="H5" wrappingType="None">
              {title}
            </Title>
          }
          subheading={subtitle ? <span className="workbench-page-subtitle">{subtitle}</span> : undefined}
          snappedSubheading={
            snappedSummary || subtitle ? (
              <span className="workbench-page-subtitle">{snappedSummary ?? subtitle}</span>
            ) : undefined
          }
          actionsBar={actions ? <div className="workbench-page-actions">{actions}</div> : undefined}
          breadcrumbs={breadcrumbs ? <div className="workbench-page-breadcrumbs">{breadcrumbs}</div> : undefined}
        >
          {status}
        </DynamicPageTitle>
      }
      headerArea={
        hasHeader ? (
          <DynamicPageHeader>
            <div className="workbench-page-header">
              {headerExtra}
              {kpis && <div className="kpi-grid">{kpis}</div>}
            </div>
          </DynamicPageHeader>
        ) : undefined
      }
      footerArea={footer ? <div className="workbench-page-footer">{footer}</div> : undefined}
    >
      <div className={`page-stack workbench-page-content${wide ? " page-stack--wide" : ""}`}>{children}</div>
    </DynamicPage>
  );
}
