import assert from "node:assert/strict";
import test from "node:test";

import { collectionPath, targetCollection, workspaceHref } from "../lib/studio";

test("workspace links carry the collection, and are bare without one", () => {
  assert.equal(workspaceHref("/ask", "abc 1"), "/ask?collection=abc%201");
  assert.equal(workspaceHref("/chat", ""), "/chat");
});

test("the target collection is the selected one, else the first, else none", () => {
  const listed = [{ id: "first" }, { id: "second" }];
  assert.equal(targetCollection("second", listed), "second");
  assert.equal(targetCollection("", listed), "first");
  assert.equal(targetCollection("", []), "");
});

test("a collection link keeps the page you are on and defaults to Unified ask", () => {
  assert.equal(collectionPath("research"), "/research");
  assert.equal(collectionPath("documents"), "/chat");
  assert.equal(collectionPath(null), "/ask");
});
