/**
 * Unit tests for listing a workspace's collections. Run with `npm test`. fetch is replaced
 * with a stub, so no network calls are made.
 */

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { collectionInfo, collectionTitle, listCollections, setCollectionResearch } from "../lib/api";

const realFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = realFetch;
});

test("a blank workspace ID returns an empty list without calling the API", async () => {
  let called = false;
  globalThis.fetch = async () => {
    called = true;
    return new Response("[]");
  };
  const items = await listCollections("http://api.test", "");
  assert.deepEqual(items, []);
  assert.equal(called, false);
});

test("the list is read from the workspace collections route", async () => {
  let requested = "";
  globalThis.fetch = async (input) => {
    requested = String(input);
    return new Response(JSON.stringify([{ id: "c1", workspace_id: "w1", title: "Contracts" }]), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };
  const items = await listCollections("http://api.test", "w1");
  assert.equal(requested, "http://api.test/workspaces/w1/collections");
  assert.deepEqual(items, [{ id: "c1", workspace_id: "w1", title: "Contracts" }]);
});

test("an API error is raised with the server's detail message", async () => {
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ detail: "Unknown workspace." }), {
      status: 404,
      headers: { "content-type": "application/json" },
    });
  await assert.rejects(() => listCollections("http://api.test", "w1"), /Unknown workspace\./);
});

test("the open collection's title is found in the workspace list", async () => {
  globalThis.fetch = async () =>
    new Response(JSON.stringify([{ id: "c1", workspace_id: "w1", title: "Contracts" }]), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  assert.equal(await collectionTitle("http://api.test", "w1", "c1"), "Contracts");
  assert.equal(await collectionTitle("http://api.test", "w1", "missing"), "");
});

test("the research flag is read from the list and changed with a PUT", async () => {
  const row = { id: "c1", workspace_id: "w1", title: "Papers", research: true };
  const seen: { url: string; method: string; body: string }[] = [];
  globalThis.fetch = async (input, init) => {
    seen.push({ url: String(input), method: init?.method ?? "GET", body: String(init?.body ?? "") });
    return new Response(JSON.stringify(init?.method === "PUT" ? row : [row]));
  };
  assert.deepEqual(await collectionInfo("http://api.test", "w1", "c1"), {
    title: "Papers",
    research: true,
  });
  assert.deepEqual(await collectionInfo("http://api.test", "w1", "other"), {
    title: "",
    research: false,
  });
  const updated = await setCollectionResearch("http://api.test", "c1", false);
  assert.equal(updated.research, true);
  const put = seen[seen.length - 1];
  assert.equal(put.url, "http://api.test/collections/c1/research");
  assert.equal(put.method, "PUT");
  assert.deepEqual(JSON.parse(put.body), { research: false });
});
