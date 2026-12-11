/**
 * Unit tests for sign-in: header building, token expiry, storage keys, and 401 handling.
 * Run with `npm test`. No network calls are made; fetch is replaced with a stub.
 */

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import {
  TOKEN_STORAGE_KEY,
  type TokenStorage,
  authHeaders,
  authedFetch,
  clearToken,
  decodeClaims,
  getToken,
  isExpired,
  msUntilExpiry,
  msUntilRefresh,
  restoreToken,
  setToken,
  signInEnabled,
  subscribe,
} from "../lib/auth";
import { dispatchResearchEvent } from "../lib/research-stream";

const NOW_MS = 1_800_000_000_000;

/** An in-memory stand-in for sessionStorage. */
function fakeStorage(): TokenStorage & { items: Map<string, string> } {
  const items = new Map<string, string>();
  return {
    items,
    getItem: (key) => items.get(key) ?? null,
    setItem: (key, value) => void items.set(key, value),
    removeItem: (key) => void items.delete(key),
  };
}

/** An unsigned JWT with these claims (the page never verifies a token; the API does). */
function jwt(claims: Record<string, unknown>): string {
  const part = (value: unknown) => Buffer.from(JSON.stringify(value)).toString("base64url");
  return `${part({ alg: "none" })}.${part(claims)}.sig`;
}

/** A token that expires this many seconds after NOW_MS... */
function tokenExpiringIn(seconds: number): string {
  return jwt({ exp: Math.floor(NOW_MS / 1000) + seconds, email: "a@b.test", name: "Ada" });
}

/** ...and one that expires an hour after the real clock, for the code that reads Date.now(). */
function freshToken(): string {
  return jwt({ exp: Math.floor(Date.now() / 1000) + 3600, email: "a@b.test", name: "Ada" });
}

const realFetch = globalThis.fetch;

afterEach(() => {
  clearToken(fakeStorage());
  globalThis.fetch = realFetch;
});

test("sign-in is on only when a client ID is set", () => {
  assert.equal(signInEnabled(""), false);
  assert.equal(signInEnabled("   "), false);
  assert.equal(signInEnabled("123.apps.googleusercontent.com"), true);
});

test("claims are read from the payload, and a token that is not a JWT has none", () => {
  assert.deepEqual(decodeClaims(tokenExpiringIn(60)), {
    exp: NOW_MS / 1000 + 60,
    email: "a@b.test",
    name: "Ada",
  });
  assert.equal(decodeClaims("not-a-jwt"), null);
  assert.equal(decodeClaims(jwt({ email: "a@b.test" })), null);
  assert.equal(decodeClaims(jwt({ exp: 1, email: "a@b.test" }))?.name, "a@b.test");
});

test("a token counts as expired inside the skew, and the refresh comes before expiry", () => {
  assert.equal(isExpired(tokenExpiringIn(3600), NOW_MS), false);
  assert.equal(isExpired(tokenExpiringIn(10), NOW_MS), true);
  assert.equal(isExpired("garbage", NOW_MS), true);
  assert.equal(msUntilRefresh(tokenExpiringIn(3600), NOW_MS), (3600 - 300) * 1000);
  assert.equal(msUntilRefresh(tokenExpiringIn(100), NOW_MS), 0);
  assert.equal(msUntilExpiry(tokenExpiringIn(3600), NOW_MS), 3600 * 1000);
  assert.equal(msUntilExpiry(tokenExpiringIn(-5), NOW_MS), 0);
});

test("the token is kept under one sessionStorage key and removed on clear", () => {
  const storage = fakeStorage();
  const token = freshToken();
  setToken(token, storage);
  assert.deepEqual([...storage.items.keys()], [TOKEN_STORAGE_KEY]);
  assert.equal(storage.items.get(TOKEN_STORAGE_KEY), token);
  assert.equal(getToken(), token);
  clearToken(storage);
  assert.equal(storage.items.size, 0);
  assert.equal(getToken(), null);
});

test("a stored token is restored after a reload, an expired one is dropped", () => {
  const storage = fakeStorage();
  storage.setItem(TOKEN_STORAGE_KEY, tokenExpiringIn(5));
  assert.equal(restoreToken(storage, NOW_MS), null);
  assert.equal(storage.items.size, 0);
  const token = freshToken();
  storage.setItem(TOKEN_STORAGE_KEY, token);
  assert.equal(restoreToken(storage), token);
  assert.equal(getToken(), token);
});

test("headers carry the bearer token, and are empty without one", () => {
  assert.deepEqual(authHeaders(), {});
  const token = freshToken();
  setToken(token, fakeStorage());
  assert.deepEqual(authHeaders(), { authorization: `Bearer ${token}` });
});

test("a request keeps its own headers and gains the bearer token", async () => {
  const token = freshToken();
  setToken(token, fakeStorage());
  let sent: RequestInit = {};
  globalThis.fetch = async (_input, init) => {
    sent = init ?? {};
    return new Response("{}", { status: 200 });
  };
  await authedFetch("http://api.test/x", { method: "POST", headers: { "content-type": "a/b" } });
  assert.deepEqual(sent.headers, { "content-type": "a/b", authorization: `Bearer ${token}` });
  assert.equal(sent.method, "POST");
});

test("without a token the request is sent exactly as given", async () => {
  let sent: RequestInit | undefined;
  globalThis.fetch = async (_input, init) => {
    sent = init;
    return new Response("{}", { status: 200 });
  };
  const init = { headers: { "content-type": "a/b" } };
  await authedFetch("http://api.test/x", init);
  assert.equal(sent, init);
});

test("a 401 response clears the token and tells the page; other errors keep it", async () => {
  setToken(freshToken(), fakeStorage());
  let changes = 0;
  const stop = subscribe(() => {
    changes += 1;
  });
  globalThis.fetch = async () => new Response("{}", { status: 404 });
  await authedFetch("http://api.test/x");
  assert.notEqual(getToken(), null);
  globalThis.fetch = async () => new Response("{}", { status: 401 });
  const response = await authedFetch("http://api.test/x");
  stop();
  assert.equal(response.status, 401);
  assert.equal(getToken(), null);
  assert.equal(changes, 1);
});

test("a research error event that carries status 401 clears the token", () => {
  setToken(freshToken(), fakeStorage());
  const handlers = { onStatus: () => {}, onDone: () => {} };
  const error = { event: "error", data: { detail: "Sign in again.", status: 401 } };
  assert.throws(() => dispatchResearchEvent(error, handlers), /Sign in again\./);
  assert.equal(getToken(), null);
  setToken(freshToken(), fakeStorage());
  const other = { event: "error", data: { detail: "Bad question." } };
  assert.throws(() => dispatchResearchEvent(other, handlers), /Bad question\./);
  assert.notEqual(getToken(), null);
});
