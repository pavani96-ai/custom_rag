"use client";

/**
 * Research mode for one collection (QueryMesh). Sends a question to the gateway, shows each
 * step of the run as it finishes, then the cited answer. Nothing is saved on the server: the
 * finished runs and the conversation ID are kept in this tab's sessionStorage, so a reload shows
 * the earlier answers and a follow-up is answered with them in mind. Sign-out or "New question"
 * clears them. Design: docs/design-research-ui.md.
 */

import { type FormEvent, type KeyboardEvent, useEffect, useState } from "react";

import {
  apiBase,
  type CitedPassage,
  collectionInfo,
  resolveWorkspaceId,
  setCollectionResearch,
} from "../../lib/api";
import {
  type ResearchRun,
  EXAMPLE_QUESTIONS,
  citedPassages,
  clearConversation,
  gatewayBase,
  limitNote,
  loadConversation,
  loadRuns,
  saveConversation,
  saveRuns,
  streamResearch,
} from "../../lib/research-stream";
import { AnswerText, SourcePanel } from "../components/answer";
import { DocumentsPanel } from "../components/documents-panel";
import { RunView } from "../components/run-trail";
import { StudioShell } from "../components/studio-shell";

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
  // Whether Query Mesh may use this collection; null until the collection has loaded.
  const [research, setResearch] = useState<boolean | null>(null);
  const [runs, setRuns] = useState<ResearchRun[]>([]);
  const [selected, setSelected] = useState<CitedPassage | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // QueryMesh keeps this conversation's earlier turns behind this ID.
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);

  const base = apiBase();

  useEffect(() => {
    setCollectionId(collectionFromUrl());
  }, []);

  // The collection whose kept runs are on screen; nothing is saved before they are restored
  // (state, not a ref, so the first save runs on the render that holds the restored runs).
  const [restoredFor, setRestoredFor] = useState("");

  // A reload, or the sign-in screen that an expired token brings up, carries on the same
  // conversation: its ID and its finished runs come back from this tab's sessionStorage.
  useEffect(() => {
    if (collectionId) {
      setConversationId(loadConversation(collectionId));
      setRuns(loadRuns(collectionId));
      setRestoredFor(collectionId);
    }
  }, [collectionId]);

  // Keep the finished runs (the ones still working are skipped) for the next reload.
  useEffect(() => {
    if (collectionId && restoredFor === collectionId) {
      saveRuns(collectionId, runs);
    }
  }, [collectionId, restoredFor, runs]);

  useEffect(() => {
    if (!collectionId) {
      return;
    }
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    // The name is a label only. When the flag cannot load the page still works: the gateway
    // refuses a collection that is not a research collection.
    collectionInfo(base, workspaceId, collectionId)
      .then((info) => {
        setCollectionTitle(info.title);
        setResearch(info.research);
      })
      .catch(() => setCollectionTitle(""));
  }, [base, collectionId]);

  /** Replace the run with this ID by the result of `change`. */
  function updateRun(id: number, change: (run: ResearchRun) => ResearchRun): void {
    setRuns((previous) => previous.map((run) => (run.id === id ? change(run) : run)));
  }

  /** Turn the collection's research flag on or off; the gateway answers only when it is on. */
  async function changeResearch(on: boolean): Promise<void> {
    setError(null);
    try {
      const updated = await setCollectionResearch(base, collectionId, on);
      setResearch(updated.research);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The setting could not be changed.");
    }
  }

  /** Start an empty session list and a new conversation; earlier answers leave the screen. */
  function startNewQuestion(): void {
    clearConversation(collectionId);
    setConversationId(undefined);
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
        { query, collection_id: collectionId, conversation_id: conversationId },
        {
          onStatus: (status) =>
            updateRun(id, (run) => ({ ...run, statuses: [...run.statuses, status] })),
          onDone: (done) => {
            if (done.conversation_id) {
              setConversationId(done.conversation_id);
              saveConversation(collectionId, done.conversation_id);
            }
            updateRun(id, (run) => ({ ...run, done, elapsedMs: Date.now() - startedAt }));
          },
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
          <label className="check-row">
            <input
              type="checkbox"
              checked={research === true}
              disabled={research === null || busy}
              onChange={(event) => void changeResearch(event.target.checked)}
            />
            Research collection
          </label>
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
          <p className="session-note">Answers stay in this browser tab until you sign out.</p>
          <DocumentsPanel
            base={base}
            collectionId={collectionId}
            canAdd={false}
            note="Query Mesh adds arXiv papers to this collection, which Custom RAG shares. Deleting a paper removes it from both."
          />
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
            {research === false ? (
              <p className="limit-note" role="note">
                Query Mesh is off for this collection, because it adds arXiv papers to the
                collection it answers over. Tick "Research collection" in the sidebar to turn it
                on, or open a research collection.
              </p>
            ) : null}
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
              <button
                type="submit"
                className="button-primary"
                disabled={busy || !draft.trim() || research === false}
              >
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
