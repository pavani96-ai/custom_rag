"use client";

/**
 * Research mode for one collection (QueryMesh). Sends a question to the gateway, shows each
 * step of the run as it finishes, then the cited answer. Nothing is saved: the sidebar lists
 * this browser session's questions only. Design: docs/design-research-ui.md.
 */

import { type FormEvent, type KeyboardEvent, useEffect, useState } from "react";

import {
  apiBase,
  type CitedPassage,
  collectionTitle as fetchCollectionTitle,
  resolveWorkspaceId,
} from "../../lib/api";
import {
  type ResearchDone,
  type ResearchStatus,
  EXAMPLE_QUESTIONS,
  citedPassages,
  gatewayBase,
  limitNote,
  streamResearch,
} from "../../lib/research-stream";
import { AnswerText, SourcePanel } from "../components/answer";
import { RunView } from "../components/run-trail";
import { StudioShell } from "../components/studio-shell";

/** One question of this session with its steps so far and, when finished, its answer. */
interface Run {
  id: number;
  question: string;
  statuses: ResearchStatus[];
  done: ResearchDone | null;
  startedAt: number;
  elapsedMs: number | null;
}

/** Read the collection ID from the page URL, or an empty string when it is missing. */
function collectionFromUrl(): string {
  return new URLSearchParams(window.location.search).get("collection") ?? "";
}

/** Send on Enter; Shift+Enter keeps its usual new line. */
function submitOnEnter(event: KeyboardEvent<HTMLTextAreaElement>): void {
  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
    event.preventDefault();
    event.currentTarget.form?.requestSubmit();
  }
}

export default function ResearchPage() {
  const [collectionId, setCollectionId] = useState("");
  const [collectionTitle, setCollectionTitle] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<CitedPassage | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const base = apiBase();

  useEffect(() => {
    setCollectionId(collectionFromUrl());
  }, []);

  useEffect(() => {
    if (!collectionId) {
      return;
    }
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    // The name is a label only: when it cannot load, the page works without it.
    fetchCollectionTitle(base, workspaceId, collectionId)
      .then(setCollectionTitle)
      .catch(() => setCollectionTitle(""));
  }, [base, collectionId]);

  /** Replace the run with this ID by the result of `change`. */
  function updateRun(id: number, change: (run: Run) => Run): void {
    setRuns((previous) => previous.map((run) => (run.id === id ? change(run) : run)));
  }

  /** Start an empty session list; earlier answers leave the screen. */
  function startNewQuestion(): void {
    setRuns([]);
    setSelected(null);
    setError(null);
  }

  /** Send the draft question and show each step of its run as the gateway reports it. */
  async function handleSend(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const query = draft.trim();
    if (!query || busy || !collectionId) {
      return;
    }
    const id = Date.now();
    const startedAt = Date.now();
    setBusy(true);
    setError(null);
    setSelected(null);
    setDraft("");
    setRuns((previous) => [
      ...previous,
      { id, question: query, statuses: [], done: null, startedAt, elapsedMs: null },
    ]);
    try {
      await streamResearch(
        gatewayBase(),
        { query, collection_id: collectionId },
        {
          onStatus: (status) =>
            updateRun(id, (run) => ({ ...run, statuses: [...run.statuses, status] })),
          onDone: (done) =>
            updateRun(id, (run) => ({ ...run, done, elapsedMs: Date.now() - startedAt })),
        },
      );
    } catch (caught) {
      setRuns((previous) => previous.filter((run) => run.id !== id));
      setDraft(query);
      setError(caught instanceof Error ? caught.message : "The research run could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  if (!collectionId) {
    return (
      <div className="home">
        <div className="panel empty-panel">
          <h1>Choose a collection</h1>
          <p className="lead">
            Open a collection from the <a href="/">collections page</a> to start a research run.
          </p>
        </div>
      </div>
    );
  }

  return (
    <StudioShell collectionId={collectionId} current="research">
      <div className={selected ? "chat-shell with-source" : "chat-shell"}>
        <nav className="chat-sidebar" aria-label="Research session">
          {collectionTitle ? (
            <p className="collection-name" title={collectionTitle}>
              {collectionTitle}
            </p>
          ) : null}
          <button
            type="button"
            className="button-primary new-chat"
            onClick={startNewQuestion}
            disabled={busy}
          >
            New question
          </button>
          <h2 className="sidebar-heading">This session</h2>
          <ul className="conversation-list">
            {runs.length === 0 ? <li className="empty">No questions yet.</li> : null}
            {runs.map((run) => (
              <li key={run.id} className="conversation-row">
                <a className="conversation-open" href={`#run-${run.id}`} title={run.question}>
                  {run.question}
                </a>
              </li>
            ))}
          </ul>
          <p className="session-note">Research answers are not saved.</p>
        </nav>

        <main className="chat-main">
          <div className="messages" aria-live="polite">
            {runs.length === 0 ? (
              <div className="chat-empty">
                <h1>Research {collectionTitle || "the collection"}</h1>
                <p className="lead">
                  QueryMesh searches this collection, keeps the passages that answer your question,
                  searches again when they do not, then writes a cited answer.
                </p>
                <ul className="examples" aria-label="Example questions">
                  {EXAMPLE_QUESTIONS.map((example) => (
                    <li key={example}>
                      <button type="button" className="button-quiet" onClick={() => setDraft(example)}>
                        {example}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
            {runs.map((run) => (
              <article key={run.id} id={`run-${run.id}`} className="message-group">
                <div className="message user">
                  <h2 className="visually-hidden">You asked</h2>
                  <p>{run.question}</p>
                </div>
                <div className="message assistant">
                  <h2 className="visually-hidden">Answer</h2>
                  <RunView run={run} running={run.done === null} />
                  {run.done ? (
                    <>
                      <AnswerText
                        message={{ content: run.done.answer, citations: citedPassages(run.done) }}
                        onSelect={setSelected}
                      />
                      {limitNote(run.done.limited_by) ? (
                        <p className="limit-note" role="note">
                          {limitNote(run.done.limited_by)}
                        </p>
                      ) : null}
                    </>
                  ) : null}
                </div>
              </article>
            ))}
          </div>

          <div className="composer">
            {error ? <p role="alert">{error}</p> : null}
            <form onSubmit={handleSend} className="chat-form">
              <textarea
                aria-label="Research question"
                maxLength={2000}
                rows={2}
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={submitOnEnter}
                placeholder="Ask a research question about these papers"
              />
              <button type="submit" className="button-primary" disabled={busy || !draft.trim()}>
                {busy ? "Researching…" : "Ask"}
              </button>
            </form>
            <p className="composer-hint">Enter to send, Shift+Enter for a new line.</p>
          </div>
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
