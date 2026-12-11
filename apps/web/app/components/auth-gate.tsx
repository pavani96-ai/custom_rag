"use client";

/**
 * Sign-in for the whole app. With no Google client ID (local dev) it renders the page as it is.
 * With one, it shows Google's sign-in button until the user signs in, then the page, and returns
 * to the button when the token is cleared (sign-out, a 401, or expiry).
 */

import { type ReactNode, useEffect, useRef } from "react";

import { AUTH_COPY, clearToken, displayName } from "../../lib/auth";
import { forgetResearchSession } from "../../lib/research-stream";
import { type GoogleIdApi, renderGoogleButton } from "../../lib/google-identity";
import {
  useGoogle,
  useRestoredSession,
  useSessionTimers,
  useSignInEnabled,
  useToken,
} from "./use-auth";

/** Google's own button, drawn into an empty element once the script is ready. */
function GoogleButton({ api }: { api: GoogleIdApi }) {
  const slot = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (slot.current) {
      renderGoogleButton(api, slot.current);
    }
  }, [api]);
  return <div ref={slot} className="signin-button" />;
}

/** The screen shown to a user who is not signed in. */
function SignInScreen({ api, failed }: { api: GoogleIdApi | null; failed: boolean }) {
  return (
    <main className="signin">
      <section className="panel signin-card">
        <h1>{AUTH_COPY.title}</h1>
        <p className="lead">{AUTH_COPY.lead}</p>
        {api ? <GoogleButton api={api} /> : null}
        {!api && !failed ? <p className="empty">{AUTH_COPY.loading}</p> : null}
        {failed ? <p role="alert">{AUTH_COPY.unavailable}</p> : null}
      </section>
    </main>
  );
}

/** Show the app to a signed-in user, the sign-in screen to everyone else. */
export function AuthGate({ children }: { children: ReactNode }) {
  const enabled = useSignInEnabled();
  const restored = useRestoredSession();
  const token = useToken();
  const { api, failed } = useGoogle(enabled);
  useSessionTimers(token, api);
  if (!enabled) {
    return <>{children}</>;
  }
  if (!restored) {
    return null;
  }
  return token ? <>{children}</> : <SignInScreen api={api} failed={failed} />;
}

/** The signed-in user's name and a sign-out button; nothing when sign-in is off. */
export function AccountBar() {
  const enabled = useSignInEnabled();
  const token = useToken();
  if (!enabled || token === null) {
    return null;
  }
  const signOut = () => {
    window.google?.accounts.id.disableAutoSelect();
    forgetResearchSession();
    clearToken();
  };
  return (
    <div className="studio-account">
      <p className="studio-label">{AUTH_COPY.signedInAs}</p>
      <p className="studio-user" title={displayName(token)}>
        {displayName(token)}
      </p>
      <button type="button" className="studio-signout" onClick={signOut}>
        {AUTH_COPY.signOut}
      </button>
    </div>
  );
}
