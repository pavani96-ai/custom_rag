/**
 * Unit tests for the documents list, reingest call, and panel helpers. Run with `npm test`.
 * fetch is replaced with a stub, so no network calls are made.
 */

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import {
  changeEmbeddingProfile,
  deleteCollection,
  deleteDocument,
  listDocuments,
  reingestDocument,
  type DocumentView,
} from "../lib/api";
import {
  addFilesToCollection,
  anyInProgress,
  canDelete,
  canReingest,
  collectionDeleteConfirmation,
  embeddingStatusLine,
  deleteConfirmation,
  statusLabel,
} from "../lib/documents";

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

test("addFilesToCollection queues stored files and reports the rest", async () => {
  const queuedIds: string[] = [];
  const api = {
    uploadFiles: async () => [
      { filename: "new.pdf", status: "stored" as const, upload_id: "u1", error: null },
      { filename: "same.pdf", status: "stored" as const, upload_id: "u2", error: null },
      { filename: "bad.exe", status: "failed" as const, upload_id: null, error: "not supported" },
    ],
    ingestUpload: async (_base: string, _collection: string, uploadId: string, name: string) => {
      queuedIds.push(uploadId);
      return {
        document_id: "d",
        job_id: "j",
        filename: name,
        status: uploadId === "u2" ? ("duplicate" as const) : ("queued" as const),
      };
    },
  };
  const problems = await addFilesToCollection(api, "http://api", "c1", []);
  assert.deepEqual(queuedIds, ["u1", "u2"]);
  assert.deepEqual(problems, [
    "same.pdf: already in this collection.",
    "bad.exe: not supported",
  ]);
});

test("delete calls the document route with DELETE and throws the server message", async () => {
  let requested = "";
  let method = "";
  globalThis.fetch = async (input, init) => {
    requested = String(input);
    method = String(init?.method);
    return new Response(null, { status: 204 });
  };
  await deleteDocument("http://api.test", "c1", "d1");
  assert.equal(requested, "http://api.test/collections/c1/documents/d1");
  assert.equal(method, "DELETE");

  globalThis.fetch = async () =>
    new Response(JSON.stringify({ detail: "This document is being indexed." }), { status: 409 });
  await assert.rejects(deleteDocument("http://api.test", "c1", "d1"), /being indexed/);
});

test("a busy document cannot be deleted, and the confirmation names the file", () => {
  assert.equal(canDelete(document("ready")), true);
  assert.equal(canDelete(document("processing")), false);
  assert.match(deleteConfirmation("a.pdf"), /"a\.pdf"/);
});

test("deleting a collection calls DELETE on the collection route", async () => {
  let requested = "";
  let method = "";
  globalThis.fetch = async (input, init) => {
    requested = String(input);
    method = String(init?.method);
    return new Response(null, { status: 204 });
  };
  await deleteCollection("http://api.test", "c1");
  assert.equal(requested, "http://api.test/collections/c1");
  assert.equal(method, "DELETE");
  assert.match(collectionDeleteConfirmation(), /whole collection/);
});

test("changing the embedding model posts the profile and its progress reads as a line", async () => {
  let body = "";
  globalThis.fetch = async (_url, init) => {
    body = String(init?.body);
    const view = { profile: "default", options: [], target: "m:768", status: "running", done: 3, total: 9 };
    return new Response(JSON.stringify(view), { status: 202 });
  };
  const view = await changeEmbeddingProfile("http://api.test", "c1", "m:768");
  assert.equal(body, JSON.stringify({ profile: "m:768" }));
  assert.match(embeddingStatusLine(view), /3 of 9 passages/);
  assert.match(embeddingStatusLine({ ...view, status: "failed" }), /failed/);
  assert.equal(embeddingStatusLine({ ...view, status: null }), "");
});
