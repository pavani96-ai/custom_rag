/**
 * Unit tests for the research run's timeline, citations, and event dispatch. Run with `npm test`.
 * No network calls are made.
 */

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type ResearchStatus,
  citedPassages,
  dispatchResearchEvent,
  lastGrade,
  limitNote,
  loadConversation,
  meshChip,
  saveConversation,
  timelineLines,
} from "../lib/research-stream";

const SEARCHED: ResearchStatus = {
  step: "retrieve",
  text: "Searched: 8 passages",
  next: "grade",
  found: 8,
  kept: null,
};
const CHECKED: ResearchStatus = {
  step: "grade",
  text: "Checked: kept 3 of 8",
  next: "synthesize",
  found: 8,
  kept: 3,
};

test("before any event the timeline shows the starting line, working", () => {
  const lines = timelineLines([], true);
  assert.deepEqual(
    lines.map((line) => [line.label, line.state]),
    [["Starting the research run", "working"]],
  );
});

test("each finished step is a done line and the next step is working", () => {
  const lines = timelineLines([SEARCHED, CHECKED], true);
  assert.deepEqual(
    lines.map((line) => [line.label, line.state]),
    [
      ["Searched: 8 passages", "done"],
      ["Checked: kept 3 of 8", "done"],
      ["Writing the answer", "working"],
    ],
  );
});

test("a grade that asks for new papers shows the arXiv step as working", () => {
  const asked: ResearchStatus = { ...CHECKED, next: "discover" };
  const lines = timelineLines([SEARCHED, asked], true);
  assert.equal(lines[lines.length - 1].label, "Looking for new papers on arXiv");
  assert.equal(lines[lines.length - 1].state, "working");
});

test("a finished run has only done lines, with unique keys", () => {
  const lines = timelineLines([SEARCHED, CHECKED], false);
  assert.ok(lines.every((line) => line.state === "done"));
  assert.equal(new Set(lines.map((line) => line.key)).size, lines.length);
});

test("citations become the chat's cited passages with their text", () => {
  const cited = citedPassages({
    answer: "A [1].",
    limited_by: null,
    trace_id: "t",
    citations: [
      {
        marker: 1,
        chunk_id: "c1",
        document_id: "d1",
        filename: "raptor.pdf",
        page: 7,
        text: "RAPTOR builds a tree.",
      },
    ],
  });
  assert.equal(cited[0].source_id, 1);
  assert.equal(cited[0].passage.filename, "raptor.pdf");
  assert.equal(cited[0].passage.text, "RAPTOR builds a tree.");
});

test("a cap shows a note; a finished run shows none", () => {
  assert.equal(limitNote(null), null);
  assert.match(limitNote("rewrites") ?? "", /rewrite limit/);
  assert.match(limitNote("steps") ?? "", /steps limit/);
  assert.equal(limitNote("blocked"), null);
  assert.equal(limitNote("not_research"), null);
  assert.match(limitNote("papers") ?? "", /queued for ingestion/);
});

test("status and done go to their handlers; an error event throws its message", () => {
  const seen: string[] = [];
  const handlers = {
    onStatus: (status: ResearchStatus) => seen.push(status.step),
    onDone: () => seen.push("done"),
  };
  dispatchResearchEvent({ event: "status", data: { ...SEARCHED } }, handlers);
  dispatchResearchEvent({ event: "done", data: {} }, handlers);
  assert.deepEqual(seen, ["retrieve", "done"]);
  assert.throws(
    () => dispatchResearchEvent({ event: "error", data: { detail: "RAG search failed." } }, handlers),
    /RAG search failed\./,
  );
});

test("the last grade is the latest status that has both counts", () => {
  assert.equal(lastGrade([SEARCHED]), null);
  assert.deepEqual(lastGrade([SEARCHED, CHECKED, SEARCHED]), { found: 8, kept: 3 });
});

test("a timeline line carries its counts for the tally", () => {
  const [searched, checked] = timelineLines([SEARCHED, CHECKED], false);
  assert.deepEqual([searched.found, searched.kept], [8, null]);
  assert.deepEqual([checked.found, checked.kept], [8, 3]);
});

test("the Mesh chip says none cited when the grader kept passages but the answer cites none", () => {
  assert.equal(meshChip(null, 0), "Done");
  assert.equal(meshChip({ found: 46, kept: 46 }, 0), "Kept 46 of 46 · none cited");
  assert.equal(meshChip({ found: 8, kept: 3 }, 2), "Kept 3 of 8");
});

test("a collection's conversation ID is kept across the sign-in screen, and a bad value is ignored", () => {
  const values = new Map<string, string>();
  const storage = {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => void values.set(key, value),
  };
  const id = "3f2b8c1e-5d4a-4b7e-9c61-0a1b2c3d4e5f";
  assert.equal(loadConversation("col-1", storage), undefined);
  saveConversation("col-1", id, storage);
  assert.equal(loadConversation("col-1", storage), id);
  assert.equal(loadConversation("col-2", storage), undefined);
  values.set("knowledge-studio.mesh-conversation.col-3", "not-an-id");
  assert.equal(loadConversation("col-3", storage), undefined);
});
