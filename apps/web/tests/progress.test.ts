/** Unit tests for the chat's waiting labels. */

import assert from "node:assert/strict";
import { test } from "node:test";

import { progressLabel, waitingLabel } from "../lib/progress";

test("waitingLabel moves through the stages as time passes", () => {
  assert.equal(waitingLabel(0), "Reading your question");
  assert.equal(waitingLabel(1499), "Reading your question");
  assert.equal(waitingLabel(1500), "Searching your documents and tables");
  assert.equal(waitingLabel(8999), "Searching your documents and tables");
  assert.equal(waitingLabel(60000), "Still working on it");
});

test("a server status note replaces the timed label", () => {
  assert.equal(progressLabel("Planning the steps", 20000), "Planning the steps");
  assert.equal(progressLabel(null, 2000), "Searching your documents and tables");
});
