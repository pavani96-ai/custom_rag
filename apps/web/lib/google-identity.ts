/**
 * A thin wrapper over Google Identity Services (the `accounts.google.com/gsi/client` script).
 * It only loads the script, initializes it with the client ID, draws the sign-in button, and asks
 * for a new ID token before the old one expires. Tokens go to `lib/auth.ts`.
 */

export const GIS_SCRIPT_URL = "https://accounts.google.com/gsi/client";

/** The reply Google gives the page after sign-in: the ID token (a JWT) is `credential`. */
export interface CredentialResponse {
  credential: string;
}

/** The part of `google.accounts.id` this app calls. */
export interface GoogleIdApi {
  initialize(config: {
    client_id: string;
    callback: (response: CredentialResponse) => void;
    auto_select?: boolean;
    cancel_on_tap_outside?: boolean;
  }): void;
  renderButton(parent: HTMLElement, options: Record<string, string | number>): void;
  prompt(): void;
  disableAutoSelect(): void;
}

declare global {
  interface Window {
    google?: { accounts: { id: GoogleIdApi } };
  }
}

/** The loaded Identity Services API, or null before the script has run. */
export function googleApi(): GoogleIdApi | null {
  return window.google?.accounts.id ?? null;
}

/** Add the Identity Services script once and resolve when it has loaded. */
export function loadGoogleScript(): Promise<GoogleIdApi> {
  const loaded = googleApi();
  if (loaded) {
    return Promise.resolve(loaded);
  }
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = GIS_SCRIPT_URL;
    script.async = true;
    script.onload = () => {
      const api = googleApi();
      return api ? resolve(api) : reject(new Error("Google sign-in did not load."));
    };
    script.onerror = () => reject(new Error("Google sign-in did not load."));
    document.head.appendChild(script);
  });
}

/**
 * Initialize Identity Services. `auto_select` lets a returning user get a new token without a
 * click when the page asks for one (`prompt`), which is how a token is renewed before it expires.
 */
export function initGoogle(
  api: GoogleIdApi,
  clientId: string,
  onCredential: (token: string) => void,
): void {
  api.initialize({
    client_id: clientId,
    callback: (response) => onCredential(response.credential),
    auto_select: true,
    cancel_on_tap_outside: false,
  });
}

/** Draw Google's sign-in button inside the element. */
export function renderGoogleButton(api: GoogleIdApi, parent: HTMLElement): void {
  api.renderButton(parent, { theme: "outline", size: "large", text: "signin_with", width: 280 });
}
