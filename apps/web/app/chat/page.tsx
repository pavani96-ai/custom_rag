"use client";

/**
 * Chat screen for one collection. Lists saved conversations, streams each answer, shows
 * numbered citations, and opens the cited page of the stored original in a new tab.
 */

import {
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
  useEffect,
  useState,
} from "react";

import {
  apiBase,
  type ChatMessage,
  type CitedPassage,
  type ConversationSummary,
  type DocumentView,
  collectionTitle as fetchCollectionTitle,
  deleteConversation,
  getConversation,
  listConversations,
  listDocuments,
  ingestUpload,
  originalUrl,
  reingestDocument,
  resolveWorkspaceId,
  uploadFiles,
} from "../../lib/api";
import {
  addFilesToCollection,
  anyInProgress,
  canReingest,
  statusLabel,
} from "../../lib/documents";
import { answerLines, splitCitations, splitEmphasis } from "../../lib/citations";
import { conversationMarkdown, exportFileName } from "../../lib/chat-export";
import { streamChat, withMessage } from "../../lib/chat-stream";

const PENDING_USER = "pending-user";
const PENDING_ASSISTANT = "pending-assistant";

/** Read the collection ID from the page URL, or an empty string when it is missing. */
function collectionFromUrl(): string {
  return new URLSearchParams(window.location.search).get("collection") ?? "";
}

/** Render plain answer text, with **bold** spans as <strong>. */
function EmphasisText({ text }: { text: string }) {
  return (
    <>
      {splitEmphasis(text).map((part, index) =>
        part.strong ? (
          <strong key={index}>{part.text}</strong>
        ) : (
          <span key={index}>{part.text}</span>
        ),
      )}
    </>
  );
}

/** Render one line of an answer, with each [n] marker as a button that selects that citation. */
function renderSegments(
  text: string,
  citations: CitedPassage[],
  onSelect: (citation: CitedPassage) => void,
) {
  const byId = new Map(citations.map((citation) => [citation.source_id, citation]));
  return splitCitations(text).map((segment, index) => {
    if (segment.kind === "text") {
      return <EmphasisText key={index} text={segment.text} />;
    }
    const citation = byId.get(segment.id);
    if (!citation) {
      return <span key={index}>[{segment.id}]</span>;
    }
    return (
      <button
        key={index}
        type="button"
        className="cite"
        onClick={() => onSelect(citation)}
        aria-label={`Show source ${segment.id}`}
      >
        [{segment.id}]
      </button>
    );
  });
}

/** Render an answer: headings, bullet lists, and paragraphs, with citations as buttons. */
function AnswerText({
  message,
  onSelect,
}: {
  message: ChatMessage;
  onSelect: (citation: CitedPassage) => void;
}) {
  return (
    <div className="answer">
      {answerLines(message.content).map((line, index) => {
        if (line.rule) {
          return <hr key={index} className="answer-rule" />;
        }
        const content = renderSegments(line.text, message.citations, onSelect);
        if (line.heading) {
          return (
            <p key={index} className={`answer-heading level-${Math.min(line.heading, 3)}`}>
              {content}
            </p>
          );
        }
        return line.bullet ? (
          <ul key={index}>
            <li>{content}</li>
          </ul>
        ) : (
          <p key={index}>{content}</p>
        );
      })}
    </div>
  );
}

/** Show the cited passage and a link that opens its page in the stored original. */
function SourcePanel({
  citation,
  base,
  collectionId,
  onClose,
}: {
  citation: CitedPassage;
  base: string;
  collectionId: string;
  onClose: () => void;
}) {
  const { passage } = citation;
  return (
    <aside className="source-panel" aria-label="Source">
      <div className="source-head">
        <span className="source-number">[{citation.source_id}]</span>
        <button type="button" className="button-quiet" onClick={onClose}>
          Close
        </button>
      </div>
      <h2 className="source-file">{passage.filename}</h2>
      <p className="source-page">Page {passage.page}</p>
      <blockquote>
        <mark>{passage.text}</mark>
      </blockquote>
      <a
        className="button-secondary"
        href={originalUrl(base, collectionId, passage.document_id, passage.page)}
        target="_blank"
        rel="noopener noreferrer"
      >
        Open page {passage.page} of the original
      </a>
    </aside>
  );
}

/** Lists the collection's documents with their status and a button to index each one again. */
function DocumentsPanel({ base, collectionId }: { base: string; collectionId: string }) {
  const [documents, setDocuments] = useState<DocumentView[]>([]);
  const [message, setMessage] = useState<string | null>(null);

  /** Reload the list; a failed read shows a message instead of breaking the page. */
  async function refresh(): Promise<void> {
    try {
      setDocuments(await listDocuments(base, collectionId));
      setMessage(null);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "Documents could not load.");
    }
  }

  useEffect(() => {
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, collectionId]);

  useEffect(() => {
    if (!anyInProgress(documents)) {
      return undefined;
    }
    const timer = setTimeout(() => void refresh(), 3000);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [documents]);

  const [adding, setAdding] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  /** Upload the picked files into this collection, queue them, then refresh the list. */
  async function addFiles(event: ChangeEvent<HTMLInputElement>): Promise<void> {
    const files = Array.from(event.currentTarget.files ?? []);
    event.currentTarget.value = "";
    if (files.length === 0) {
      return;
    }
    setAdding(true);
    setMessage(null);
    setNotice(null);
    try {
      const api = { uploadFiles, ingestUpload };
      const problems = await addFilesToCollection(api, base, collectionId, files);
      const queued = files.length - problems.length;
      const plural = queued === 1 ? "" : "s";
      setNotice(queued > 0 ? `${queued} file${plural} queued for indexing.` : null);
      setMessage(problems.length > 0 ? problems.join(" ") : null);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "Files could not be added.");
    } finally {
      setAdding(false);
    }
    await refresh();
  }

  /** Queue one document again, then refresh so its status shows as queued. */
  async function reingest(documentId: string): Promise<void> {
    try {
      await reingestDocument(base, collectionId, documentId);
      setMessage(null);
    } catch (caught) {
      setMessage(caught instanceof Error ? caught.message : "Reingest could not start.");
    }
    await refresh();
  }

  return (
    <details className="documents" open>
      <summary>Documents ({documents.length})</summary>
      <label className={adding ? "add-files busy" : "add-files"}>
        <input
          type="file"
          multiple
          className="visually-hidden"
          onChange={(event) => void addFiles(event)}
          disabled={adding}
        />
        {adding ? "Adding files…" : "Add files"}
      </label>
      {notice ? (
        <p className="notice" role="status">
          {notice}
        </p>
      ) : null}
      {message ? <p role="alert">{message}</p> : null}
      <ul className="document-list" aria-label="Documents">
        {documents.map((item) => (
          <li key={item.document_id} className={`document-row state-${item.status}`}>
            <span className="status-dot" aria-hidden="true" />
            <span className="document-text">
              <span className="file-name" title={item.filename}>
                {item.filename}
              </span>
              <span className="document-status">{statusLabel(item)}</span>
            </span>
            <button
              type="button"
              className="button-quiet"
              disabled={!canReingest(item)}
              onClick={() => void reingest(item.document_id)}
              aria-label={`Index ${item.filename} again`}
            >
              Reindex
            </button>
          </li>
        ))}
      </ul>
    </details>
  );
}

/** Save the conversation as a Markdown file through a temporary download link. */
function downloadConversation(title: string, messages: ChatMessage[]): void {
  const blob = new Blob([conversationMarkdown(title, messages)], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = exportFileName(title);
  link.click();
  URL.revokeObjectURL(url);
}

/** Send on Enter; Shift+Enter keeps its usual new line. */
function submitOnEnter(event: KeyboardEvent<HTMLTextAreaElement>): void {
  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
    event.preventDefault();
    event.currentTarget.form?.requestSubmit();
  }
}

export default function ChatPage() {
  const [collectionId, setCollectionId] = useState("");
  const [collectionTitle, setCollectionTitle] = useState("");
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selected, setSelected] = useState<CitedPassage | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The latest progress note of a multistep answer, shown until its first words arrive.
  const [progress, setProgress] = useState<string | null>(null);

  const base = apiBase();

  useEffect(() => {
    setCollectionId(collectionFromUrl());
  }, []);

  useEffect(() => {
    if (!collectionId) {
      return;
    }
    listConversations(base, collectionId)
      .then(setConversations)
      .catch((caught: unknown) =>
        setError(caught instanceof Error ? caught.message : "Could not load conversations."),
      );
  }, [base, collectionId]);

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

  /** Load a saved conversation into the message list. */
  async function openConversation(conversationId: string): Promise<void> {
    setError(null);
    setSelected(null);
    try {
      const detail = await getConversation(base, collectionId, conversationId);
      setActiveId(detail.id);
      setMessages(detail.messages);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not open the conversation.");
    }
  }

  /** Refresh the history list after a turn finishes. */
  async function refreshList(): Promise<void> {
    setConversations(await listConversations(base, collectionId));
  }

  /** Start an empty conversation. The next question creates it on the server. */
  function startNewChat(): void {
    setActiveId(null);
    setMessages([]);
    setSelected(null);
    setError(null);
  }

  /** Delete the open conversation after the user confirms, then show an empty chat. */
  async function removeActiveConversation(): Promise<void> {
    if (!activeId || !window.confirm("Delete this chat? This cannot be undone.")) {
      return;
    }
    try {
      await deleteConversation(base, collectionId, activeId);
      startNewChat();
      await refreshList();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The chat could not be deleted.");
    }
  }

  const activeTitle =
    conversations.find((conversation) => conversation.id === activeId)?.title ?? "Conversation";

  /** Send the draft question and stream the answer into a placeholder message. */
  async function handleSend(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const query = draft.trim();
    if (!query || busy || !collectionId) {
      return;
    }
    const now = new Date().toISOString();
    setBusy(true);
    setError(null);
    setDraft("");
    setMessages((previous) => [
      ...previous,
      { id: PENDING_USER, role: "user", content: query, citations: [], created_at: now },
      { id: PENDING_ASSISTANT, role: "assistant", content: "", citations: [], created_at: now },
    ]);

    let conversationId = activeId;
    let streamed = "";
    try {
      await streamChat(
        base,
        collectionId,
        { query, conversation_id: activeId ?? undefined },
        {
          onConversation: (id) => {
            conversationId = id;
            setActiveId(id);
          },
          onDelta: (text) => {
            setProgress(null);
            streamed += text;
            setMessages((previous) =>
              withMessage(previous, {
                id: PENDING_ASSISTANT,
                role: "assistant",
                content: streamed,
                citations: [],
                created_at: now,
              }),
            );
          },
          onStatus: (text) => setProgress(text),
          onDone: () => undefined,
        },
      );
      if (conversationId) {
        const detail = await getConversation(base, collectionId, conversationId);
        setMessages(detail.messages);
      }
      await refreshList();
    } catch (caught) {
      setMessages((previous) =>
        previous.filter((item) => item.id !== PENDING_USER && item.id !== PENDING_ASSISTANT),
      );
      setDraft(query);
      setError(caught instanceof Error ? caught.message : "The answer could not be completed.");
    } finally {
      setProgress(null);
      setBusy(false);
    }
  }

  if (!collectionId) {
    return (
      <div className="home">
        <div className="panel empty-panel">
          <h1>Choose a collection</h1>
          <p className="lead">
            Open a collection from the <a href="/">collections page</a> to start a chat.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className={selected ? "chat-shell with-source" : "chat-shell"}>
      <nav className="chat-sidebar" aria-label="Conversations">
        <a className="brand" href="/">
          Evidence desk
        </a>
        <a className="back-link" href="/">
          All collections
        </a>
        {collectionTitle ? (
          <p className="collection-name" title={collectionTitle}>
            {collectionTitle}
          </p>
        ) : null}
        <button
          type="button"
          className="button-primary new-chat"
          onClick={startNewChat}
          disabled={busy}
        >
          New chat
        </button>
        <h2 className="sidebar-heading">Conversations</h2>
        <ul className="conversation-list">
          {conversations.length === 0 ? <li className="empty">No conversations yet.</li> : null}
          {conversations.map((conversation) => (
            <li key={conversation.id}>
              <button
                type="button"
                title={conversation.title}
                aria-current={conversation.id === activeId ? "true" : undefined}
                onClick={() => openConversation(conversation.id)}
                disabled={busy}
              >
                {conversation.title}
              </button>
            </li>
          ))}
        </ul>
        <DocumentsPanel base={base} collectionId={collectionId} />
      </nav>

      <main className="chat-main">
        {activeId && messages.length > 0 ? (
          <div className="chat-toolbar">
            <h1 className="chat-title" title={activeTitle}>
              {activeTitle}
            </h1>
            <button
              type="button"
              className="button-secondary"
              onClick={() => downloadConversation(activeTitle, messages)}
              disabled={busy}
            >
              Download
            </button>
            <button
              type="button"
              className="button-danger"
              onClick={() => void removeActiveConversation()}
              disabled={busy}
            >
              Delete
            </button>
          </div>
        ) : null}
        <div className="messages" aria-live="polite">
          {messages.length === 0 ? (
            <div className="chat-empty">
              <h1>Ask {collectionTitle || "the collection"}</h1>
              <p className="lead">
                Ask about the documents and tables in this collection. Answers come only from
                them; a question they cannot answer says so.
              </p>
            </div>
          ) : null}
          {messages.map((message) => (
            <article key={message.id} className={`message ${message.role}`}>
              <h2 className="visually-hidden">
                {message.role === "user" ? "You asked" : "Answer"}
              </h2>
              {message.id === PENDING_ASSISTANT && !message.content ? (
                <p className="progress" role="status">
                  {progress ?? "Reading the documents"}…
                </p>
              ) : message.role === "assistant" ? (
                <AnswerText message={message} onSelect={setSelected} />
              ) : (
                <p>{message.content}</p>
              )}
            </article>
          ))}
        </div>

        <div className="composer">
          {error ? <p role="alert">{error}</p> : null}
          <form onSubmit={handleSend} className="chat-form">
            <textarea
              aria-label="Question"
              maxLength={2000}
              rows={2}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={submitOnEnter}
              placeholder="Ask a question about these documents"
            />
            <button type="submit" className="button-primary" disabled={busy || !draft.trim()}>
              {busy ? "Answering…" : "Ask"}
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
  );
}
