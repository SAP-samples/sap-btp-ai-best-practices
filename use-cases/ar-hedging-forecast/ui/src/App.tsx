/**
 * Application shell for the AR Cash Forecast & Hedging Workbench.
 *
 * Features:
 * - Role-dedicated SideNavigation (2 focused pages per business role).
 * - Conditional Role Switcher (visible in public/local demo mode or for BTP
 *   accounts holding multiple Role Collections; hidden for single-role BTP users).
 * - Company code selector for Business Partners responsible for several
 *   company codes (a single code is shown as a label; HM/Auditor see none).
 * - Global forecast cycle selector, live notification bell & popover, and
 *   Reset Demo Cycle control (public/local modes, or when the API sets
 *   DEMO_RESET_ENABLED=true; read from `can_reset_demo` of GET /api/me).
 * - Joule button (diamond icon, ShellBar assistant slot) that opens the
 *   role-scoped chat assistant panel (src/assistant).
 */
import { lazy, Suspense, useEffect, useState } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router";
import {
  Avatar,
  BusyIndicator,
  Button,
  Link,
  List,
  ListItemStandard,
  MessageStrip,
  NavigationLayout,
  Option,
  Popover,
  Select,
  ShellBar,
  ShellBarBranding,
  SideNavigation,
  SideNavigationItem,
  ToggleButton,
  UserMenu,
  UserMenuAccount
} from "@ui5/webcomponents-react";

import {
  DEFAULT_ROUTE_BY_ROLE,
  isFloorplanPath,
  isPathAllowedForRole,
  navRoutesForRole,
  routes
} from "./routes";
import { useAppUi } from "./state/AppUiContext";
import { useUserSession } from "./state/UserSessionContext";
import type { AppRole } from "./types/workbench";
import { fmtTimestamp, ROLE_LABELS } from "./utils/format";

// Loaded on first open so the chat code does not slow down the first page load.
const AssistantPanel = lazy(() => import("./assistant/AssistantPanel"));

export default function App() {
  const navigate = useNavigate();
  const location = useLocation();
  const { sideNavCollapsed, toggleSideNav, assistantOpen, setAssistantOpen } = useAppUi();
  const {
    user,
    loading,
    sessionExpired,
    canSignOut,
    initials,
    signOut,
    activeRole,
    switchRole,
    companyCodes,
    selectedCompanyCode,
    setSelectedCompanyCode,
    cycles,
    selectedCycle,
    setSelectedCycle,
    notifications,
    unreadCount,
    resetDemoCycle
  } = useUserSession();

  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const [userMenuOpener, setUserMenuOpener] = useState<HTMLElement | null>(null);
  const [notifOpen, setNotifOpen] = useState(false);
  const [notifOpener, setNotifOpener] = useState<HTMLElement | null>(null);
  const [resetting, setResetting] = useState(false);

  // Redirect automatically whenever active role changes or user lands on a disallowed route
  useEffect(() => {
    if (loading) return;
    if (!isPathAllowedForRole(location.pathname, activeRole)) {
      navigate(DEFAULT_ROUTE_BY_ROLE[activeRole], { replace: true });
    }
  }, [loading, activeRole, location.pathname, navigate]);

  const roleNavItems = navRoutesForRole(activeRole);
  const isDemoMode = user ? user.auth_mode !== "xsuaa" : false;

  const header = (
    <>
      <ShellBar
        assistant={
          <ToggleButton
            icon="da"
            tooltip="Joule"
            accessibleName="Open Joule assistant"
            pressed={assistantOpen}
            onClick={() => setAssistantOpen(!assistantOpen)}
          />
        }
        notificationsCount={unreadCount > 0 ? String(unreadCount) : undefined}
        showNotifications
        onNotificationsClick={(event) => {
          setNotifOpener(event.detail.targetRef);
          setNotifOpen((o) => !o);
        }}
        startButton={<Button icon="menu2" onClick={toggleSideNav} tooltip="Toggle navigation" />}
        branding={
          <ShellBarBranding logo={<img src="/images/SAP_logo.svg" alt="SAP" />}>
            AR Cash Forecast & Hedging Workbench
          </ShellBarBranding>
        }
        profile={
          <Avatar
            initials={initials || undefined}
            icon={initials ? undefined : "person-placeholder"}
            accessibleName={user ? `Profile: ${user.display_name}` : "Profile"}
          />
        }
        onProfileClick={(event) => {
          setUserMenuOpener(event.detail.targetRef);
          setUserMenuOpen((open) => !open);
        }}
      />

      <UserMenu
        open={userMenuOpen}
        opener={userMenuOpener}
        onClose={() => setUserMenuOpen(false)}
        onSignOutClick={(event) => {
          event.preventDefault();
          setUserMenuOpen(false);
          signOut();
        }}
        footer={canSignOut ? undefined : <span />}
        accounts={
          <UserMenuAccount
            selected
            titleText={user?.display_name ?? "Signed-in user"}
            subtitleText={`${ROLE_LABELS[activeRole]}${user?.email ? ` · ${user.email}` : ""}`}
            avatarInitials={initials || undefined}
          />
        }
      />

      <Popover
        open={notifOpen}
        opener={notifOpener}
        onClose={() => setNotifOpen(false)}
        headerText={`Unread Notifications (${unreadCount})`}
        style={{ width: "min(440px, 92vw)" }}
      >
        {notifications.filter((n) => !n.is_read).length === 0 ? (
          <div style={{ padding: "0.9rem 1rem" }} className="muted">
            No unread notifications for {ROLE_LABELS[activeRole]}.
          </div>
        ) : (
          <List>
            {notifications
              .filter((n) => !n.is_read)
              .slice(0, 6)
              .map((n) => (
                <ListItemStandard
                  key={n.notification_id}
                  description={`${n.message} · ${fmtTimestamp(n.created_at)}`}
                  additionalText="Unread"
                  additionalTextState="Information"
                  onClick={() => {
                    setNotifOpen(false);
                    if (activeRole === "business_partner") {
                      navigate("/bp/notifications");
                    } else if (activeRole === "hedge_manager") {
                      navigate("/hm/notifications");
                    }
                  }}
                >
                  {n.title}
                </ListItemStandard>
              ))}
          </List>
        )}
        {activeRole !== "auditor" && (
          <div
            style={{
              padding: "0.65rem 1rem",
              borderTop: "1px solid var(--app-border)",
              display: "flex",
              justifyContent: "flex-end"
            }}
          >
            <Button
              design="Emphasized"
              onClick={() => {
                setNotifOpen(false);
                navigate(
                  activeRole === "business_partner"
                    ? "/bp/notifications"
                    : "/hm/notifications"
                );
              }}
            >
              View All Notifications ({notifications.length})
            </Button>
          </div>
        )}
      </Popover>
    </>
  );

  const sideNavigation = (
    <SideNavigation
      onSelectionChange={(event) => {
        const path = event.detail.item.dataset.path;
        if (path) {
          navigate(path);
        }
      }}
    >
      {roleNavItems.map((route) => (
        <SideNavigationItem
          key={route.path}
          data-path={route.path}
          text={route.title}
          icon={route.icon}
          selected={location.pathname.startsWith(route.path)}
        />
      ))}
    </SideNavigation>
  );

  return (
    <NavigationLayout
      mode={sideNavCollapsed ? "Collapsed" : "Expanded"}
      header={header}
      sideContent={sideNavigation}
    >
      <div className="app-body">
        <div className="context-toolbar">
          <div className="context-toolbar-group">
            <span className="role-badge">{ROLE_LABELS[activeRole]}</span>
            {companyCodes.length > 1 && (
              <Select
                accessibleName="Company Code"
                onChange={(e) => {
                  const val = e.detail.selectedOption?.dataset.company;
                  if (val) setSelectedCompanyCode(val);
                }}
              >
                {companyCodes.map((code) => (
                  <Option key={code} data-company={code} selected={selectedCompanyCode === code}>
                    Company code {code}
                  </Option>
                ))}
              </Select>
            )}
            {companyCodes.length === 1 && (
              <span className="muted" style={{ fontWeight: 600 }}>
                Company code {companyCodes[0]}
              </span>
            )}
            {cycles.length > 0 && (
              <Select
                accessibleName="Forecast Cycle"
                onChange={(e) => {
                  const val = e.detail.selectedOption?.dataset.cycle;
                  if (val) setSelectedCycle(val);
                }}
              >
                {cycles.map((c) => (
                  <Option
                    key={c.origin_cycle}
                    data-cycle={c.origin_cycle}
                    selected={selectedCycle === c.origin_cycle}
                  >
                    Cycle {c.origin_cycle} {c.is_historical ? "(Closed)" : "(Active)"}
                  </Option>
                ))}
              </Select>
            )}
          </div>

          <div className="context-toolbar-group">
            {user?.can_switch_role && (
              <>
                <span className="muted" style={{ fontWeight: 600 }}>
                  {isDemoMode ? "Demo Role:" : "Active Role:"}
                </span>
                <Select
                  accessibleName="Switch Role"
                  onChange={(e) => {
                    const next = e.detail.selectedOption?.dataset.role as AppRole | undefined;
                    if (next && next !== activeRole) {
                      void switchRole(next).then(() => {
                        navigate(DEFAULT_ROUTE_BY_ROLE[next], { replace: true });
                      });
                    }
                  }}
                >
                  {(user.roles ?? ["business_partner", "hedge_manager", "auditor"]).map((r) => (
                    <Option key={r} data-role={r} selected={activeRole === r}>
                      {ROLE_LABELS[r]}
                    </Option>
                  ))}
                </Select>
              </>
            )}

            {/* Shown when the API allows the reset (public/local mode or DEMO_RESET_ENABLED=true). */}
            {user?.can_reset_demo && (
              <Button
                design="Transparent"
                icon="reset"
                style={{ flexShrink: 0 }}
                disabled={resetting}
                onClick={async () => {
                  setResetting(true);
                  try {
                    await resetDemoCycle();
                  } finally {
                    setResetting(false);
                  }
                }}
              >
                Reset Demo
              </Button>
            )}
          </div>
        </div>

        {sessionExpired && (
          <div className="session-banner">
            <MessageStrip design="Negative" hideCloseButton>
              Your sign-in session has expired.{" "}
              <Link onClick={() => window.location.reload()}>Sign in again</Link>
            </MessageStrip>
          </div>
        )}

        {assistantOpen && !loading && user && (
          <Suspense fallback={null}>
            <AssistantPanel />
          </Suspense>
        )}

        {/* Pages on an SAP page layout scroll by themselves: no shell padding or scrollbar (routes.tsx floorplan). */}
        <div className={isFloorplanPath(location.pathname) ? "content content--floorplan" : "content"}>
          {loading ? (
            <BusyIndicator active className="content-loading" />
          ) : (
            <Suspense fallback={<BusyIndicator active className="content-loading" />}>
              <Routes>
                {routes
                  .filter((r) => r.roles.includes(activeRole))
                  .map(({ path, Component }) => (
                    <Route key={path} path={path} element={<Component />} />
                  ))}
                <Route
                  path="*"
                  element={<Navigate to={DEFAULT_ROUTE_BY_ROLE[activeRole]} replace />}
                />
              </Routes>
            </Suspense>
          )}
        </div>
      </div>
    </NavigationLayout>
  );
}
