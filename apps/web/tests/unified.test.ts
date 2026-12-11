import assert from "node:assert/strict";
import test from "node:test";

import type { AskAnswer, CitedPassage } from "../lib/api";
import {
  type AskRun,
  loadAskRuns,
  papersCited,
  routeLabel,
  saveAskRuns,
  sourceLines,
  sourceTally,
  sqlStatements,
  waitingNote,
} from "../lib/unified";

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

test("finished ask runs come back after leaving the page; a run still working is not kept", () => {
  const values = new Map<string, string>();
  const storage = {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => void values.set(key, value),
    removeItem: (key: string) => void values.delete(key),
  };
  const done = { state: "error", message: "off" } as const;
  const finished: AskRun = {
    id: 1, question: "q1", rag: done, statuses: [], mesh: done, startedAt: 1, elapsedMs: 5,
  };
  const working: AskRun = { ...finished, id: 2, question: "q2", rag: { state: "working" } };
  saveAskRuns("c1", [finished, working], storage);
  assert.deepEqual(loadAskRuns("c1", storage), [finished]);
  assert.deepEqual(loadAskRuns("other", storage), []);
  values.set("knowledge-studio.ask-runs.c1", "not json");
  assert.deepEqual(loadAskRuns("c1", storage), []);
});

test("the waiting note names only the side still working", () => {
  assert.equal(waitingNote(true, true), "Waiting for both sides…");
  assert.equal(waitingNote(true, false), "Waiting for Custom RAG…");
  assert.equal(waitingNote(false, true), "Waiting for Query Mesh…");
});
