import assert from "node:assert/strict";
import test from "node:test";

import type { AskAnswer, CitedPassage } from "../lib/api";
import { papersCited, routeLabel, sourceLines, sourceTally, sqlStatements } from "../lib/unified";

/** A cited passage in a file and on a page, for the tests. */
function cited(filename: string, page: number, id: number): CitedPassage {
  const passage = { chunk_id: `c${id}`, document_id: "d", filename, page, text: "t", score: 1 };
  return { source_id: id, passage, rerank_score: 1 };
}

test("route chip text names known routes and falls back for a missing one", () => {
  assert.equal(routeLabel("sql"), "Table query (SQL)");
  assert.equal(routeLabel("hybrid"), "Hybrid search");
  assert.equal(routeLabel(null), "Not routed");
  assert.equal(routeLabel("something-new"), "Not routed");
});

test("sql statements are listed only when a table query ran", () => {
  const base = { answer: "a", sources: [], route: "sql" };
  const ran: AskAnswer = {
    ...base,
    executed_sql: [{ sql: "SELECT 1", columns: ["x"], rows: [[1]] }],
  };
  assert.deepEqual(sqlStatements(ran), ["SELECT 1"]);
  assert.deepEqual(sqlStatements({ ...base, executed_sql: null }), []);
});

test("source lines and paper counts drop repeats and keep first-cited order", () => {
  const sources = [cited("a.pdf", 3, 1), cited("b.pdf", 1, 2), cited("a.pdf", 3, 3)];
  assert.deepEqual(sourceLines(sources), ["a.pdf, p. 3", "b.pdf, p. 1"]);
  assert.deepEqual(papersCited(sources.map((item) => item.passage)), [
    { filename: "a.pdf", passages: 2 },
    { filename: "b.pdf", passages: 1 },
  ]);
  assert.equal(sourceTally(3, 2), "Sources: 3 via RAG, 2 via Mesh");
});
