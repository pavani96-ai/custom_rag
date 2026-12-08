/**
 * Unit tests for splitting an answer into lines, headings, rules, and citations. Run with
 * `npm test`.
 */

import assert from "node:assert/strict";
import { test } from "node:test";

import { answerLines, splitCitations } from "../lib/citations";

test("a Markdown rule line becomes a rule, not text", () => {
  const lines = answerLines("Intro\n---\n***\n___\nNext");
  assert.deepEqual(
    lines.map((line) => (line.rule ? "rule" : line.text)),
    ["Intro", "rule", "rule", "rule", "Next"],
  );
});

test("a dash bullet is still a bullet, and a short dash run stays text", () => {
  const [bullet, dashes] = answerLines("- item\n--");
  assert.deepEqual(bullet, { bullet: true, text: "item" });
  assert.equal(dashes.rule, undefined);
});

test("headings keep their level and lose the hashes", () => {
  const [heading] = answerLines("## What it is");
  assert.deepEqual(heading, { bullet: false, text: "What it is", heading: 2 });
});

test("citation groups split into one marker per number", () => {
  const segments = splitCitations("See [1, 2].");
  assert.deepEqual(segments, [
    { kind: "text", text: "See " },
    { kind: "cite", id: 1 },
    { kind: "text", text: ", " },
    { kind: "cite", id: 2 },
    { kind: "text", text: "." },
  ]);
});
