/**
 * Signed-in user session, active role switcher (for public/local showcase or
 * multi-role XSUAA accounts), selected company code (Business Partners with
 * several company codes), selected forecast cycle, and live notifications.
 *
 * Company codes: a Business Partner only works on the company codes of their
 * BTP role collections (``user.company_codes``). The selected one is sent as
 * ``X-Company-Code`` on every API call and the cycle list is filtered to it.
 * Hedge Managers and Auditors have a global view (no header, no selector).
 */

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode
} from "react";

import {
  behindApprouter,
  LOGOUT_PATH,
  onSessionExpired,
  setActiveRoleHeader,
  setCompanyCodeHeader
} from "../services/api";
import { api } from "../services/workbenchApi";
import type {
  AppRole,
  CurrentUser,
  CycleInfo,
  NotificationItem
} from "../types/workbench";
import { defaultCycle, keepOrDefaultCycle } from "../utils/cycles";

const ROLE_STORAGE_KEY = "arcf-active-role";
const COMPANY_CODE_STORAGE_KEY = "arcf-company-code";

export interface UserSessionState {
  user: CurrentUser | null;
  loading: boolean;
  sessionExpired: boolean;
  canSignOut: boolean;
  initials: string;
  signOut: () => void;
  activeRole: AppRole;
  switchRole: (role: AppRole) => Promise<void>;
  /** Company codes the user can choose from (empty for a global view). */
  companyCodes: string[];
  /** Company code currently in use, or null for a global view. */
  selectedCompanyCode: string | null;
  setSelectedCompanyCode: (companyCode: string) => void;
  /** Cycles of the selected company code (all cycles for a global view). */
  cycles: CycleInfo[];
  selectedCycle: string;
  setSelectedCycle: (cycle: string) => void;
  notifications: NotificationItem[];
  unreadCount: number;
  refreshNotifications: () => Promise<void>;
  refreshAll: () => void;
  reloadToken: number;
  resetDemoCycle: () => Promise<void>;
}

const UserSessionContext = createContext<UserSessionState | null>(null);

export function computeInitials(displayName?: string | null): string {
  if (!displayName) return "";
  const parts = displayName
    .trim()
    .split(/[\s._-]+/)
    .filter(Boolean);
  if (parts.length === 0) return "";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

function loadStoredRole(): AppRole | null {
  try {
    const val = sessionStorage.getItem(ROLE_STORAGE_KEY);
    if (val === "business_partner" || val === "hedge_manager" || val === "auditor") {
      return val;
    }
  } catch {
    /* ignore storage errors */
  }
  return null;
}

/**
 * Company codes a user may pick: only Business Partners are restricted.
 * "*" means "all company codes" (HM, Auditor, demo without configuration).
 */
export function selectableCompanyCodes(me: CurrentUser): string[] {
  if (me.active_role !== "business_partner") return [];
  return (me.company_codes ?? []).filter((code) => code !== "*");
}

function loadStoredCompanyCode(): string | null {
  try {
    return sessionStorage.getItem(COMPANY_CODE_STORAGE_KEY);
  } catch {
    return null;
  }
}

function storeCompanyCode(companyCode: string | null): void {
  try {
    if (companyCode) {
      sessionStorage.setItem(COMPANY_CODE_STORAGE_KEY, companyCode);
    } else {
      sessionStorage.removeItem(COMPANY_CODE_STORAGE_KEY);
    }
  } catch {
    /* ignore storage errors */
  }
}

/**
 * Choose the company code to use after loading the user: keep the stored
 * choice when it is still assigned, otherwise take the first assigned code.
 * Also sets the X-Company-Code header so the next API calls are scoped.
 */
function applyCompanyScope(me: CurrentUser): string | null {
  const codes = selectableCompanyCodes(me);
  const stored = loadStoredCompanyCode();
  const chosen = codes.length === 0 ? null : stored && codes.includes(stored) ? stored : codes[0];
  setCompanyCodeHeader(chosen);
  storeCompanyCode(chosen);
  return chosen;
}

export function UserSessionProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<CurrentUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [sessionExpired, setSessionExpired] = useState(false);
  const [allCycles, setAllCycles] = useState<CycleInfo[]>([]);
  const [selectedCompanyCode, setSelectedCompanyCodeState] = useState<string | null>(null);
  const [selectedCycle, setSelectedCycle] = useState<string>("");
  const [notifications, setNotifications] = useState<NotificationItem[]>([]);
  const [unreadCount, setUnreadCount] = useState(0);
  const [reloadToken, setReloadToken] = useState(0);

  const loadNotifications = useCallback(async () => {
    try {
      const data = await api.getNotifications();
      setNotifications(data.notifications);
      setUnreadCount(data.unread_count);
    } catch {
      /* non-fatal */
    }
  }, []);

  const loadBootstrap = useCallback(async () => {
    try {
      const me = await api.getMe();
      setUser(me);
      setActiveRoleHeader(me.can_switch_role ? me.active_role : null);
      const company = applyCompanyScope(me);
      setSelectedCompanyCodeState(company);
      const [cyclesResp, notifResp] = await Promise.all([
        api.getCycles(),
        api.getNotifications().catch(() => ({ notifications: [], unread_count: 0 }))
      ]);
      setAllCycles(cyclesResp.cycles);
      const visible = cyclesResp.cycles.filter((c) => !company || c.company_code === company);
      if (visible.length > 0) {
        setSelectedCycle((prev) => keepOrDefaultCycle(prev, visible));
      }
      setNotifications(notifResp.notifications);
      setUnreadCount(notifResp.unread_count);
    } catch (error) {
      console.warn("Could not initialize session:", error);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const stored = loadStoredRole();
    if (stored) {
      setActiveRoleHeader(stored);
    }
    const unsubscribe = onSessionExpired(() => setSessionExpired(true));
    void loadBootstrap();
    return () => unsubscribe();
  }, [loadBootstrap]);

  const switchRole = useCallback(
    async (role: AppRole) => {
      setActiveRoleHeader(role);
      try {
        sessionStorage.setItem(ROLE_STORAGE_KEY, role);
      } catch {
        /* ignore */
      }
      const me = await api.getMe();
      setUser(me);
      setSelectedCompanyCodeState(applyCompanyScope(me));
      await loadNotifications();
      setReloadToken((n) => n + 1);
    },
    [loadNotifications]
  );

  const setSelectedCompanyCode = useCallback(
    (companyCode: string) => {
      if (!user || !selectableCompanyCodes(user).includes(companyCode)) return;
      setCompanyCodeHeader(companyCode);
      storeCompanyCode(companyCode);
      setSelectedCompanyCodeState(companyCode);
      const visible = allCycles.filter((c) => c.company_code === companyCode);
      if (visible.length > 0) {
        setSelectedCycle((prev) => keepOrDefaultCycle(prev, visible));
      }
      setReloadToken((n) => n + 1);
    },
    [user, allCycles]
  );

  const companyCodes = useMemo(() => (user ? selectableCompanyCodes(user) : []), [user]);
  const cycles = useMemo(
    () =>
      selectedCompanyCode
        ? allCycles.filter((c) => c.company_code === selectedCompanyCode)
        : allCycles,
    [allCycles, selectedCompanyCode]
  );

  const refreshAll = useCallback(() => {
    void loadBootstrap();
    setReloadToken((n) => n + 1);
  }, [loadBootstrap]);

  const resetDemoCycle = useCallback(async () => {
    const cycle = defaultCycle(cycles);
    if (!cycle) return;
    await api.resetDemoCycle(cycle);
    setSelectedCycle(cycle);
    await loadBootstrap();
    setReloadToken((n) => n + 1);
  }, [cycles, loadBootstrap]);

  const canSignOut = behindApprouter() && (user ? user.sign_in_required : true);
  const initials = useMemo(() => computeInitials(user?.display_name), [user?.display_name]);
  const activeRole: AppRole = user?.active_role ?? "business_partner";

  const signOut = useCallback(() => {
    window.location.assign(LOGOUT_PATH);
  }, []);

  const value = useMemo<UserSessionState>(
    () => ({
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
      refreshNotifications: loadNotifications,
      refreshAll,
      reloadToken,
      resetDemoCycle
    }),
    [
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
      notifications,
      unreadCount,
      loadNotifications,
      refreshAll,
      reloadToken,
      resetDemoCycle
    ]
  );

  return <UserSessionContext.Provider value={value}>{children}</UserSessionContext.Provider>;
}

export function useUserSession(): UserSessionState {
  const context = useContext(UserSessionContext);
  if (!context) {
    throw new Error("useUserSession must be used inside <UserSessionProvider>");
  }
  return context;
}
