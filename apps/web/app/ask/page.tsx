"use client";

/**
 * Unified ask for one collection: one question goes to the custom RAG (through the router, so a
 * table question runs SQL) and to QueryMesh at the same time. Each side shows how it worked and
 * has its own cited answer; the two are not merged. Nothing is saved. Design:
 * docs/design-research-ui.md, "Unified ask".
 */

import { type FormEvent, useEffect, useState } from "react";

import {
  type AskAnswer,
  type CitedPassage,
  apiBase,
  askCollection,
  collectionInfo,
  resolveWorkspaceId,
} from "../../lib/api";
import {
  type ResearchDone,
  type ResearchStatus,
  citedPassages,
  gatewayBase,
  lastGrade,
  limitNote,
  meshChip,
  loadConversation,
  saveConversation,
  streamResearch,
} from "../../lib/research-stream";
import {
  type AskRun,
  type Side,
  loadAskRuns,
  papersCited,
  routeLabel,
  saveAskRuns,
  sourceLines,
  sourceTally,
  sqlStatements,
  waitingNote,
} from "../../lib/unified";
import { AnswerText, SourcePanel } from "../components/answer";
import { RunView, seconds } from "../components/run-trail";
import { StudioShell } from "../components/studio-shell";

const EXAMPLES = [
  "What do the papers in this collection have in common?",
  "Which documents mention a deadline, and what does each one say?",
];

/** Shown in the QueryMesh card when the collection is not a research collection. */
const MESH_OFF =
  "Query Mesh is off for this collection: it adds arXiv papers to the collection it answers " +
  "over. Turn on \"Research collection\" on the Query Mesh page to use it here.";

/** Read the collection ID from the page URL, or an empty string when it is missing. */
function collectionFromUrl(): string {
  return new URLSearchParams(window.location.search).get("collection") ?? "";
}

/** The message of a caught error, or a fallback. */
function messageOf(caught: unknown, fallback: string): string {
  return caught instanceof Error ? caught.message : fallback;
}

/** How many sources the two sides cited together, for the line under the title. */
function sourcesUsed(run: AskRun): number {
  const rag = run.rag.state === "done" ? run.rag.value.sources.length : 0;
  const mesh = run.mesh.state === "done" ? run.mesh.value.citations.length : 0;
  return rag + mesh;
}

/** The custom RAG card (teal): the route that answered, its cited files, and any SQL it ran. */
function RagCard({ side }: { side: Side<AskAnswer> }) {
  return (
    <section className="ask-card ask-rag" aria-label="Custom RAG">
      <header className="ask-card-head">
        <h3>Custom RAG</h3>
        {side.state === "done" ? (
          <span className="ask-chip">Router: {routeLabel(side.value.route)}</span>
        ) : null}
        {side.state === "working" ? <span className="ask-chip">Routing</span> : null}
      </header>
      {side.state === "working" ? <p className="ask-note">Routing and searching…</p> : null}
      {side.state === "error" ? <p role="alert">{side.message}</p> : null}
      {side.state === "done" ? (
        <>
          <ul className="ask-sources">
            {sourceLines(side.value.sources).map((line) => (
              <li key={line}>{line}</li>
            ))}
            {side.value.sources.length === 0 ? (
              <li className="ask-note">No passages cited.</li>
            ) : null}
          </ul>
          {sqlStatements(side.value).map((sql) => (
            <div key={sql}>
              <p className="ask-label">Generated SQL (read-only)</p>
              <pre className="ask-sql">{sql}</pre>
            </div>
          ))}
        </>
      ) : null}
    </section>
  );
}

/** The QueryMesh card (indigo): the run trail, then the papers its answer cited. */
function MeshCard({ run }: { run: AskRun }) {
  const progress = { statuses: run.statuses, startedAt: run.startedAt, elapsedMs: run.elapsedMs };
  const side = run.mesh;
  const grade = lastGrade(run.statuses);
  return (
    <section className="ask-card ask-mesh" aria-label="Query Mesh">
      <header className="ask-card-head">
        <h3>Query Mesh</h3>
        {side.state === "working" ? <span className="ask-chip">Running</span> : null}
        {side.state === "done" ? (
          <span className="ask-chip">{meshChip(grade, side.value.citations.length)}</span>
        ) : null}
      </header>
      {side.state === "error" ? <p role="alert">{side.message}</p> : null}
      {side.state !== "error" ? <RunView run={progress} running={side.state === "working"} /> : null}
      {side.state === "done" ? (
        <>
          <p className="ask-label">Papers cited</p>
          <ul className="ask-sources">
            {papersCited(side.value.citations).map((paper) => (
              <li key={paper.filename}>
                {paper.filename}
                <span className="ask-note"> · {paper.passages} passages</span>
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </section>
  );
}

/** The two answers of one run, each with its own citation buttons, and the sources tally. */
function Answers({ run, onSelect }: { run: AskRun; onSelect: (c: CitedPassage) => void }) {
  const { rag, mesh } = run;
  const ragSources = rag.state === "done" ? rag.value.sources : [];
  const meshSources = mesh.state === "done" ? citedPassages(mesh.value) : [];
  const finished = rag.state !== "working" && mesh.state !== "working";
  return (
    <section className="ask-answers" aria-label="Answers">
      <h2>Answer</h2>
      {rag.state === "done" ? (
        <div>
          <p className="ask-label">
            <span className="ask-tag rag">RAG</span> Custom RAG
          </p>
          <AnswerText
            message={{ content: rag.value.answer, citations: ragSources }}
            onSelect={onSelect}
          />
        </div>
      ) : null}
      {mesh.state === "done" ? (
        <div>
          <p className="ask-label">
            <span className="ask-tag mesh">MESH</span> Query Mesh
          </p>
          <AnswerText
            message={{ content: mesh.value.answer, citations: meshSources }}
            onSelect={onSelect}
          />
          {limitNote(mesh.value.limited_by) ? (
            <p className="limit-note" role="note">
              {limitNote(mesh.value.limited_by)}
            </p>
          ) : null}
        </div>
      ) : null}
      {!finished ? <p className="ask-note">
          {waitingNote(rag.state === "working", mesh.state === "working")}
        </p> : null}
      {finished ? (
        <p className="ask-note">
          {sourceTally(ragSources.length, meshSources.length)} · Each claim links to its source
          passage
        </p>
      ) : null}
    </section>
  );
}

export default function AskPage() {
  const [collectionId, setCollectionId] = useState("");
  const [collectionTitle, setCollectionTitle] = useState("");
  // Whether QueryMesh may use this collection; null until it has loaded.
  const [research, setResearch] = useState<boolean | null>(null);
  const [runs, setRuns] = useState<AskRun[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const [selected, setSelected] = useState<CitedPassage | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  // QueryMesh keeps this conversation's history (last turns plus a summary) behind this ID.
  const [meshConversation, setMeshConversation] = useState<string | undefined>(undefined);

  const base = apiBase();
  const active = runs.find((run) => run.id === activeId) ?? null;

  useEffect(() => {
    setCollectionId(collectionFromUrl());
  }, []);

  // The sign-in screen replaces this page when a token expires; carry on the same conversation.
  // The collection whose kept runs are on screen; nothing is saved before they are restored
  // (state, not a ref, so the first save runs on the render that holds the restored runs).
  const [restoredFor, setRestoredFor] = useState("");

  // Coming back to this page, or a reload, shows the finished questions again: they are kept
  // in this tab's sessionStorage, next to the QueryMesh conversation ID.
  useEffect(() => {
    if (collectionId) {
      setMeshConversation(loadConversation(collectionId));
      const kept = loadAskRuns(collectionId);
      setRuns(kept);
      setActiveId(kept.length > 0 ? kept[kept.length - 1].id : null);
      setRestoredFor(collectionId);
    }
  }, [collectionId]);

  // Keep the finished runs (the ones still working are skipped) for the next visit.
  useEffect(() => {
    if (collectionId && restoredFor === collectionId) {
      saveAskRuns(collectionId, runs);
    }
  }, [collectionId, restoredFor, runs]);

  useEffect(() => {
    if (!collectionId) {
      return;
    }
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    // The name is a label only. When the flag cannot load, QueryMesh is still asked and the
    // gateway refuses a collection that is not a research collection.
    collectionInfo(base, workspaceId, collectionId)
      .then((info) => {
        setCollectionTitle(info.title);
        setResearch(info.research);
      })
      .catch(() => setCollectionTitle(""));
  }, [base, collectionId]);

  /** Replace the run with this ID by the result of `change`. */
  function updateRun(id: number, change: (run: AskRun) => AskRun): void {
    setRuns((previous) => previous.map((run) => (run.id === id ? change(run) : run)));
  }

  /** Ask the custom RAG; a failure shows in its card and does not stop QueryMesh. */
  async function askRag(id: number, query: string): Promise<void> {
    try {
      const value = await askCollection(base, collectionId, query);
      updateRun(id, (run) => ({ ...run, rag: { state: "done", value } }));
    } catch (caught) {
      const message = messageOf(caught, "The custom RAG could not answer.");
      updateRun(id, (run) => ({ ...run, rag: { state: "error", message } }));
    }
  }

  /** Run QueryMesh; a failure shows in its card and does not stop the custom RAG. */
  async function askMesh(id: number, query: string): Promise<void> {
    const handlers = {
      onStatus: (status: ResearchStatus) =>
        updateRun(id, (run) => ({ ...run, statuses: [...run.statuses, status] })),
      onDone: (value: ResearchDone) => {
        setMeshConversation(value.conversation_id);
        if (value.conversation_id) {
          saveConversation(collectionId, value.conversation_id);
        }
        updateRun(id, (run) => ({ ...run, mesh: { state: "done", value } }));
      },
    };
    const body = { query, collection_id: collectionId, conversation_id: meshConversation };
    try {
      await streamResearch(gatewayBase(), body, handlers);
    } catch (caught) {
      const message = messageOf(caught, "QueryMesh could not answer.");
      updateRun(id, (run) => ({ ...run, mesh: { state: "error", message } }));
    }
  }

  /** Send the draft to both sides at once and record when the slower one finishes. */
  async function handleSend(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const query = draft.trim();
    if (!query || busy || !collectionId) {
      return;
    }
    const id = Date.now();
    setBusy(true);
    setSelected(null);
    setDraft("");
    // A collection that is not a research collection gets the custom RAG only.
    const meshOff = research === false;
    const fresh: AskRun = {
      id, question: query, rag: { state: "working" }, statuses: [],
      mesh: meshOff ? { state: "error", message: MESH_OFF } : { state: "working" },
      startedAt: id, elapsedMs: null,
    };
    setRuns((previous) => [...previous, fresh]);
    setActiveId(id);
    await Promise.all([askRag(id, query), meshOff ? Promise.resolve() : askMesh(id, query)]);
    updateRun(id, (run) => ({ ...run, elapsedMs: Date.now() - id }));
    setBusy(false);
  }

  if (!collectionId) {
    return (
      <StudioShell collectionId="" current="ask">
        <div className="home">
          <div className="panel empty-panel">
            <h1>Choose a collection</h1>
            <p className="lead">
              Pick a collection in the menu, or <a href="/">create one</a>, to ask across it.
            </p>
          </div>
        </div>
      </StudioShell>
    );
  }

  return (
    <StudioShell collectionId={collectionId} current="ask">
      <div className={selected ? "ask-shell with-source" : "ask-shell"}>
        <main className="ask-main">
          <p className="ask-crumb">Unified ask</p>
          <header className="ask-title">
            <h1>Ask across {collectionTitle || "your documents"}</h1>
            {active && active.elapsedMs !== null ? (
              <p className="ask-last">
                Last run {seconds(active.elapsedMs)} · {sourcesUsed(active)} sources used
              </p>
            ) : null}
          </header>

          <form className="ask-question" onSubmit={handleSend}>
            <label htmlFor="ask-input">Question</label>
            <div className="ask-question-row">
              <input
                id="ask-input"
                maxLength={2000}
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                placeholder="e.g. Which papers cover graph retrieval, and how do they differ?"
              />
              <button type="submit" className="button-primary" disabled={busy || !draft.trim()}>
                {busy ? "Asking…" : "Ask"}
              </button>
            </div>
            {runs.length === 0 ? (
              <ul className="ask-chips" aria-label="Example questions">
                {EXAMPLES.map((example) => (
                  <li key={example}>
                    <button type="button" onClick={() => setDraft(example)}>
                      {example}
                    </button>
                  </li>
                ))}
              </ul>
            ) : null}
          </form>

          {runs.length > 1 ? (
            <ul className="ask-chips" aria-label="Earlier questions">
              {runs.map((run) => (
                <li key={run.id}>
                  <button
                    type="button"
                    aria-pressed={run.id === activeId}
                    onClick={() => { setActiveId(run.id); setSelected(null); }}
                  >
                    {run.question}
                  </button>
                </li>
              ))}
            </ul>
          ) : null}

          {active ? (
            <>
              <p className="ask-asked">
                <span>You asked</span> {active.question}
              </p>
              <div className="ask-panels">
                <RagCard side={active.rag} />
                <MeshCard run={active} />
              </div>
              <Answers run={active} onSelect={setSelected} />
            </>
          ) : null}
        </main>

        {selected ? (
          <SourcePanel
            citation={selected}
            base={base}
            collectionId={collectionId}
            onClose={() => setSelected(null)}
          />
        ) : null}
      </div>
    </StudioShell>
  );
}
