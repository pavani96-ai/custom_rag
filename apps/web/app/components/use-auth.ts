"use client";

import { useEffect, useState, useSyncExternalStore } from "react";

import {
  clearToken,
  getToken,
  googleClientId,
  msUntilExpiry,
  msUntilRefresh,
  restoreToken,
  setToken,
  signInEnabled,
  subscribe,
} from "../../lib/auth";
import { type GoogleIdApi, initGoogle, loadGoogleScript } from "../../lib/google-identity";

/** The current ID token (null when signed out); the page re-renders when it changes. */
export function useToken(): string | null {
  return useSyncExternalStore(
    subscribe,
    () => getToken(),
    () => null,
  );
}

/** True when sign-in is turned on for this build (the client ID is set). */
export function useSignInEnabled(): boolean {
  return signInEnabled(googleClientId());
}

/**
 * Restores a stored token after a reload. Returns false until that has been tried, so the page
 * does not flash the sign-in screen for a user who is signed in.
 */
export function useRestoredSession(): boolean {
  const [restored, setRestored] = useState(false);
  useEffect(() => {
    restoreToken();
    setRestored(true);
  }, []);
  return restored;
}

/** Loads Google Identity Services when sign-in is on; `failed` is true if it cannot load. */
export function useGoogle(enabled: boolean): { api: GoogleIdApi | null; failed: boolean } {
  const [api, setApi] = useState<GoogleIdApi | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!enabled) {
      return;
    }
    loadGoogleScript()
      .then((loaded) => {
        initGoogle(loaded, googleClientId(), setToken);
        setApi(loaded);
      })
      .catch(() => setFailed(true));
  }, [enabled]);
  return { api, failed };
}

/**
 * Keeps a signed-in session alive. Shortly before the token expires it asks Google for a new one
 * (a returning user gets it without a click). If none arrives, the token expires and the page
 * returns to the sign-in screen; a 401 from the API does the same at any time.
 */
export function useSessionTimers(token: string | null, api: GoogleIdApi | null): void {
  useEffect(() => {
    if (token === null) {
      return undefined;
    }
    const refresh = setTimeout(() => api?.prompt(), msUntilRefresh(token));
    const expire = setTimeout(() => clearToken(), msUntilExpiry(token));
    return () => {
      clearTimeout(refresh);
      clearTimeout(expire);
    };
  }, [token, api]);
}
