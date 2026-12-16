/**
 * Thin HTTP client for the FastAPI backend with SAP approuter CSRF handling,
 * 401 session-expiry detection, and optional role header forwarding for
 * public/local showcase or multi-role XSUAA switching.
 */
export const API_BASE_URL = (
  import.meta.env?.VITE_API_BASE_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");

export const AJAX_HEADERS: Readonly<Record<string, string>> = Object.freeze({
  "X-Requested-With": "XMLHttpRequest"
});

export const SESSION_EXPIRED_STATUS = 401;
export const LOGOUT_PATH = "/do/logout";
export const CSRF_HEADER = "X-CSRF-Token";
export const CSRF_TOKEN_PATH = "/api/me";
export const DEMO_ROLE_HEADER = "X-Demo-Role";
export const ACTIVE_ROLE_HEADER = "X-Active-Role";
/** Company code a Business Partner works on (validated by the API against the user's roles). */
export const COMPANY_CODE_HEADER = "X-Company-Code";

const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

export type HttpMethod = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";

let activeRoleHeader: string | null = null;

export function setActiveRoleHeader(role: string | null): void {
  activeRoleHeader = role;
}

export function getActiveRoleHeader(): string | null {
  return activeRoleHeader;
}

let companyCodeHeader: string | null = null;

/**
 * Set the company code sent with every API call (X-Company-Code).
 * Pass null for roles with a global view (Hedge Manager, Auditor).
 */
export function setCompanyCodeHeader(companyCode: string | null): void {
  companyCodeHeader = companyCode;
}

export function getCompanyCodeHeader(): string | null {
  return companyCodeHeader;
}

export function behindApprouter(baseUrl: string = API_BASE_URL): boolean {
  return baseUrl === "";
}

export function needsCsrfToken(method?: string, baseUrl: string = API_BASE_URL): boolean {
  return behindApprouter(baseUrl) && !SAFE_METHODS.has((method || "GET").toUpperCase());
}

let csrfToken: string | null = null;
const sessionExpiredListeners = new Set<() => void>();

export function onSessionExpired(listener: () => void): () => void {
  sessionExpiredListeners.add(listener);
  return () => {
    sessionExpiredListeners.delete(listener);
  };
}

function notifySessionExpired(): void {
  for (const listener of sessionExpiredListeners) {
    listener();
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(status ? `${status}: ${detail}` : detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function fetchCsrfToken(fetchImpl: typeof fetch, baseUrl: string): Promise<string | null> {
  const response = await fetchImpl(`${baseUrl}${CSRF_TOKEN_PATH}`, {
    method: "GET",
    headers: { ...AJAX_HEADERS, [CSRF_HEADER]: "Fetch" }
  });
  return response.headers.get(CSRF_HEADER);
}

function withCsrfToken(init: RequestInit, token: string | null): RequestInit {
  if (!token) return init;
  return {
    ...init,
    headers: {
      ...((init.headers as Record<string, string>) || {}),
      [CSRF_HEADER]: token
    }
  };
}

export interface CsrfFetchOptions {
  fetchImpl?: typeof fetch;
  baseUrl?: string;
}

export async function csrfFetch(
  url: string,
  init: RequestInit,
  options: CsrfFetchOptions = {}
): Promise<Response> {
  const { fetchImpl = fetch, baseUrl = API_BASE_URL } = options;
  if (!needsCsrfToken(init.method, baseUrl)) {
    return fetchImpl(url, init);
  }
  csrfToken ??= await fetchCsrfToken(fetchImpl, baseUrl);
  const response = await fetchImpl(url, withCsrfToken(init, csrfToken));
  if (response.status !== 403 || response.headers.get(CSRF_HEADER)?.toLowerCase() !== "required") {
    return response;
  }
  csrfToken = await fetchCsrfToken(fetchImpl, baseUrl);
  return fetchImpl(url, withCsrfToken(init, csrfToken));
}

export function resetCsrfToken(): void {
  csrfToken = null;
}

/**
 * Throw ApiError for a non-2xx response (and signal session expiry on 401).
 * Exported for streaming callers (chat assistant) that read the body themselves.
 */
export async function checked(response: Response): Promise<Response> {
  if (!response.ok) {
    if (response.status === SESSION_EXPIRED_STATUS) {
      notifySessionExpired();
    }
    const content = await response.text();
    let detail = content || response.statusText || "Request failed";
    try {
      const parsed = JSON.parse(content) as { detail?: unknown; error?: unknown };
      const extracted = parsed.detail ?? parsed.error;
      if (extracted !== undefined) {
        detail = typeof extracted === "string" ? extracted : JSON.stringify(extracted);
      }
    } catch {
      /* Keep non-JSON server responses as-is. */
    }
    throw new ApiError(response.status, detail);
  }
  return response;
}

/**
 * Build the standard request headers: AJAX marker, active role, company code
 * and JSON content type. Exported for the chat assistant's streaming fetch.
 */
export function buildHeaders(
  headers: Record<string, string> = {},
  multipart = false
): Record<string, string> {
  const roleHeaders: Record<string, string> = activeRoleHeader
    ? {
        [DEMO_ROLE_HEADER]: activeRoleHeader,
        [ACTIVE_ROLE_HEADER]: activeRoleHeader
      }
    : {};
  const companyHeaders: Record<string, string> = companyCodeHeader
    ? { [COMPANY_CODE_HEADER]: companyCodeHeader }
    : {};
  return {
    ...AJAX_HEADERS,
    ...roleHeaders,
    ...companyHeaders,
    ...(multipart ? {} : { "Content-Type": "application/json" }),
    ...headers
  };
}

export async function request<T = unknown>(
  endpoint: string,
  method: HttpMethod = "GET",
  body: unknown = null,
  headers: Record<string, string> = {}
): Promise<T> {
  const multipart = typeof FormData !== "undefined" && body instanceof FormData;
  const response = await checked(
    await csrfFetch(`${API_BASE_URL}${endpoint}`, {
      method,
      headers: buildHeaders(headers, multipart),
      body: body === null ? undefined : multipart ? body : JSON.stringify(body)
    })
  );

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export async function downloadFile(
  endpoint: string,
  fallbackFilename: string,
  method: HttpMethod = "GET"
): Promise<void> {
  const response = await checked(
    await csrfFetch(`${API_BASE_URL}${endpoint}`, {
      method,
      headers: buildHeaders({}, true)
    })
  );
  const blob = await response.blob();
  const disp = response.headers.get("Content-Disposition") || "";
  const match = disp.match(/filename="?([^"]+)"?/i);
  const filename = match?.[1] || fallbackFilename;
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
