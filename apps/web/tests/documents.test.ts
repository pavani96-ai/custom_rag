/**
 * Unit tests for the documents list, reingest call, and panel helpers. Run with `npm test`.
 * fetch is replaced with a stub, so no network calls are made.
 */

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { listDocuments, reingestDocument, type DocumentView } from "../lib/api";
import { anyInProgress, canReingest, statusLabel } from "../lib/documents";

const realFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = realFetch;
});

function document(status: DocumentView["status"], error: string | null = null): DocumentView {
  return { document_id: "d1", filename: "a.pdf", status, error_message: error, updated_at: "" };
}

test("documents are listed from the collection documents route", async () => {
  let requested = "";
  globalThis.fetch = async (input) => {
    requested = String(input);
    return new Response(JSON.stringify([document("ready")]));
  };
  const items = await listDocuments("http://api.test", "c1");
  assert.equal(requested, "http://api.test/collections/c1/documents");
  assert.equal(items[0].filename, "a.pdf");
});

test("reingest posts to the document reingest route", async () => {
  let requested = "";
  let method = "";
  globalThis.fetch = async (input, init) => {
    requested = String(input);
    method = String(init?.method);
    return new Response(
      JSON.stringify({ document_id: "d1", job_id: "j1", filename: "a.pdf", status: "queued" }),
    );
  };
  const result = await reingestDocument("http://api.test", "c1", "d1");
  assert.equal(requested, "http://api.test/collections/c1/documents/d1/reingest");
  assert.equal(method, "POST");
  assert.equal(result.job_id, "j1");
});

test("only ready and failed documents can be reingested", () => {
  assert.equal(canReingest(document("ready")), true);
  assert.equal(canReingest(document("failed")), true);
  assert.equal(canReingest(document("queued")), false);
  assert.equal(canReingest(document("processing")), false);
});

test("the panel keeps refreshing while a document is in progress", () => {
  assert.equal(anyInProgress([document("ready"), document("processing")]), true);
  assert.equal(anyInProgress([document("ready"), document("failed")]), false);
});

test("a failed document's label carries its error", () => {
  assert.equal(statusLabel(document("failed", "No text")), "failed: No text");
  assert.equal(statusLabel(document("ready")), "ready");
});
