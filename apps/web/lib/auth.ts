/**
 * Sign-in with Google. `NEXT_PUBLIC_GOOGLE_CLIENT_ID` unset means local dev mode: no sign-in UI,
 * no token, and the API acts as its dev user. When it is set, the Google ID token is kept in
 * memory and in sessionStorage (never localStorage, never logged), sent as a bearer token on
 * every request, and dropped on a 401 or at expiry, which returns the app to the sign-in screen.
 * The token is only decoded here to show the name and to time the refresh; the API verifies it.
 */

/** sessionStorage key of the ID token. */
export const TOKEN_STORAGE_KEY = "knowledge-studio.id-token";
/** Ask Google for a fresh token this long before the current one expires. */
export const REFRESH_LEAD_SECONDS = 300;
/** A token this close to its expiry counts as expired (clock difference, request time). */
export const EXPIRY_SKEW_SECONDS = 30;

// User-facing sign-in text.
export const AUTH_COPY = {
  title: "Sign in to Knowledge Studio",
  lead: "Use your Google account to open your collections.",
  loading: "Loading sign-in...",
  unavailable: "Google sign-in could not be loaded. Check your connection and reload the page.",
  signOut: "Sign out",
  signedInAs: "Signed in as",
};

/** The part of `Storage` this module uses (sessionStorage, or a fake in tests). */
export interface TokenStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/** What the page shows about the signed-in user and uses to time the token. */
export interface TokenClaims {
  /** Expiry as seconds since the epoch. */
  exp: number;
  email: string;
  name: string;
}

let currentToken: string | null = null;
const listeners = new Set<() => void>();

/** The Google OAuth client ID from the build-time public setting, trimmed ("" when unset). */
export function googleClientId(): string {
  return (process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID ?? "").trim();
}

/** True when a client ID is set, so the app asks the user to sign in. */
export function signInEnabled(clientId: string): boolean {
  return clientId.trim() !== "";
}

/** The browser's sessionStorage, or null where it is missing or blocked. */
function sessionStore(): TokenStorage | null {
  try {
    return typeof sessionStorage === "undefined" ? null : sessionStorage;
  } catch {
    return null;
  }
}

/** Decode a base64url string to text. */
function decodeBase64Url(value: string): string {
  const base64 = value.replace(/-/g, "+").replace(/_/g, "/");
  const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}

/** Read the expiry, email, and name from a JWT's payload without verifying it; null if unusable. */
export function decodeClaims(token: string): TokenClaims | null {
  try {
    const claims = JSON.parse(decodeBase64Url(token.split(".")[1] ?? "")) as Record<string, unknown>;
    if (typeof claims.exp !== "number") {
      return null;
    }
    const email = typeof claims.email === "string" ? claims.email : "";
    const name = typeof claims.name === "string" && claims.name ? claims.name : email;
    return { exp: claims.exp, email, name };
  } catch {
    return null;
  }
}

/** True when the token cannot be decoded or is within the skew of its expiry. */
export function isExpired(token: string, nowMs: number = Date.now()): boolean {
  const claims = decodeClaims(token);
  return claims === null || claims.exp * 1000 - EXPIRY_SKEW_SECONDS * 1000 <= nowMs;
}

/** Milliseconds until the token should be refreshed (0 when that time has passed). */
export function msUntilRefresh(token: string, nowMs: number = Date.now()): number {
  const claims = decodeClaims(token);
  return claims === null ? 0 : Math.max(0, claims.exp * 1000 - REFRESH_LEAD_SECONDS * 1000 - nowMs);
}

/** Milliseconds until the token expires (0 when it already has). */
export function msUntilExpiry(token: string, nowMs: number = Date.now()): number {
  const claims = decodeClaims(token);
  return claims === null ? 0 : Math.max(0, claims.exp * 1000 - nowMs);
}

/** The name to show for a token: the Google name, else the email, else an empty string. */
export function displayName(token: string): string {
  return decodeClaims(token)?.name ?? "";
}

/** Tell the page that the token changed (it shows the app, or the sign-in screen). */
function notify(): void {
  listeners.forEach((listener) => listener());
}

/** Call the listener whenever the token is set or cleared. Returns the function that stops it. */
export function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Keep a new ID token in memory and in sessionStorage. */
export function setToken(token: string, storage: TokenStorage | null = sessionStore()): void {
  currentToken = token;
  storage?.setItem(TOKEN_STORAGE_KEY, token);
  notify();
}

/** Forget the token (sign-out, a 401, or expiry). The page returns to the sign-in screen. */
export function clearToken(storage: TokenStorage | null = sessionStore()): void {
  const had = currentToken !== null;
  currentToken = null;
  storage?.removeItem(TOKEN_STORAGE_KEY);
  if (had) {
    notify();
  }
}

/** The token to send now, or null when there is none or it has expired. */
export function getToken(nowMs: number = Date.now()): string | null {
  return currentToken !== null && !isExpired(currentToken, nowMs) ? currentToken : null;
}

/** Load a stored token that has not expired (after a reload). Returns it, or null. */
export function restoreToken(
  storage: TokenStorage | null = sessionStore(),
  nowMs: number = Date.now(),
): string | null {
  const stored = storage?.getItem(TOKEN_STORAGE_KEY) ?? null;
  if (stored === null || isExpired(stored, nowMs)) {
    storage?.removeItem(TOKEN_STORAGE_KEY);
    return null;
  }
  setToken(stored, storage);
  return stored;
}

/** The Authorization header for the signed-in user, or an empty object when there is no token. */
export function authHeaders(): Record<string, string> {
  const token = getToken();
  return token === null ? {} : { authorization: `Bearer ${token}` };
}

/** Drop the token when the server refused it (HTTP 401), which shows the sign-in screen. */
export function handleUnauthorized(status: number): void {
  if (status === 401) {
    clearToken();
  }
}

/** fetch with the bearer token added; a 401 response clears the token. */
export async function authedFetch(
  input: RequestInfo | URL,
  init: RequestInit = {},
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  const auth = authHeaders();
  const merged =
    "authorization" in auth
      ? { ...init, headers: { ...Object.fromEntries(new Headers(init.headers)), ...auth } }
      : init;
  const response = await fetchImpl(input, merged);
  handleUnauthorized(response.status);
  return response;
}
