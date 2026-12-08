"use client";

/**
 * Collection setup and upload screen. Creates the collection, uploads the selected PDFs,
 * then queues indexing for each stored file and shows per-file status.
 */

import { type ChangeEvent, type FormEvent, useEffect, useState } from "react";

import {
  apiBase,
  createCollection,
  getJob,
  ingestUpload,
  listCollections,
  resolveWorkspaceId,
  uploadFiles,
  type CollectionForm,
  type CollectionSummary,
} from "../lib/api";
import {
  applyJobStatus,
  applyUploadResults,
  isFinished,
  markIngestFailed,
  markQueued,
  mergeFiles,
  pendingRows,
  type FileRow,
} from "../lib/upload-state";

const POLL_INTERVAL_MS = 2000;
const MAX_POLL_ROUNDS = 300;

/** Wait for the given number of milliseconds. */
function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const EMPTY_FORM: CollectionForm = {
  title: "",
  description: "",
  instructions: "",
  format: "auto",
  length: "standard",
};


/** Queue indexing for every stored file, one request each, updating rows as results arrive. */
async function queueStoredFiles(
  base: string,
  collectionId: string,
  start: FileRow[],
  onChange: (rows: FileRow[]) => void,
): Promise<FileRow[]> {
  let rows = start;
  for (let index = 0; index < rows.length; index += 1) {
    const row = rows[index];
    if (row.state !== "stored" || !row.uploadId) {
      continue;
    }
    try {
      const result = await ingestUpload(base, collectionId, row.uploadId, row.name);
      rows = markQueued(rows, index, result);
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : "Indexing could not start.";
      rows = markIngestFailed(rows, index, message);
    }
    onChange(rows);
  }
  return rows;
}

/** Poll each queued job until every file is ready or failed, or the polling limit is reached. */
async function pollJobStatus(
  base: string,
  collectionId: string,
  start: FileRow[],
  onChange: (rows: FileRow[]) => void,
): Promise<void> {
  let rows = start;
  for (let round = 0; round < MAX_POLL_ROUNDS; round += 1) {
    const pending = rows
      .map((row, index) => ({ row, index }))
      .filter(({ row }) => row.jobId && !isFinished(row));
    if (pending.length === 0) {
      return;
    }
    await delay(POLL_INTERVAL_MS);
    for (const { row, index } of pending) {
      try {
        const job = await getJob(base, collectionId, row.jobId ?? "");
        rows = applyJobStatus(rows, index, job);
      } catch {
        // A failed status read is retried on the next round.
      }
    }
    onChange(rows);
  }
}

export default function Home() {
  const [form, setForm] = useState<CollectionForm>(EMPTY_FORM);
  const [rows, setRows] = useState<FileRow[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [chatCollectionId, setChatCollectionId] = useState<string | null>(null);
  const [picked, setPicked] = useState<File[]>([]);
  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const [listError, setListError] = useState<string | null>(null);
  const [listLoaded, setListLoaded] = useState(false);

  /** Load the workspace's collections into the list. A failure shows a message, not a crash. */
  async function refreshCollections(): Promise<void> {
    try {
      const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
      setCollections(await listCollections(apiBase(), workspaceId));
      setListError(null);
    } catch (caught) {
      setListError(caught instanceof Error ? caught.message : "Collections could not load.");
    } finally {
      setListLoaded(true);
    }
  }

  useEffect(() => {
    void refreshCollections();
  }, []);

  /** Add the files from the picker to the list, then clear the picker so it can be used again. */
  function handlePick(event: ChangeEvent<HTMLInputElement>): void {
    const incoming = Array.from(event.currentTarget.files ?? []);
    setPicked((current) => mergeFiles(current, incoming));
    event.currentTarget.value = "";
  }

  /** Drop one file from the list before submitting. */
  function removePicked(index: number): void {
    setPicked((current) => current.filter((_, position) => position !== index));
  }

  /** Run the three steps in order and report failures without losing per-file state. */
  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const files = picked;
    setError(null);
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    if (!workspaceId) {
      setError("Workspace is not configured. Set NEXT_PUBLIC_WORKSPACE_ID in .env and rebuild.");
      return;
    }
    if (files.length === 0) {
      setError("Choose at least one file.");
      return;
    }
    setBusy(true);
    try {
      const base = apiBase();
      const collection = await createCollection(base, workspaceId, form);
      setChatCollectionId(collection.id);
      void refreshCollections();
      const uploading = pendingRows(files.map((file) => file.name));
      setRows(uploading.map((row) => ({ ...row, state: "uploading", message: "Uploading." })));
      const results = await uploadFiles(base, collection.id, files);
      const stored = applyUploadResults(uploading, results);
      setRows(stored);
      const queued = await queueStoredFiles(base, collection.id, stored, setRows);
      await pollJobStatus(base, collection.id, queued, setRows);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="home">
      <header className="masthead">
        <a className="brand" href="/">
          Evidence desk
        </a>
        <p className="masthead-note">Answers from your documents, each one traced to its page.</p>
      </header>

      <div className="home-grid">
        <section className="collections" aria-label="Your collections">
          <h2>Your collections</h2>
          {listError ? <p role="alert">{listError}</p> : null}
          {!listLoaded ? <p className="empty">Loading collections…</p> : null}
          {listLoaded && collections.length === 0 && !listError ? (
            <p className="empty">No collections yet. Create one to start asking questions.</p>
          ) : null}
          {collections.length > 0 ? (
            <ul className="collection-list">
              {collections.map((item) => (
                <li key={item.id}>
                  <a href={`/chat?collection=${item.id}`}>
                    <span className="collection-title">{item.title}</span>
                    <span className="collection-action">Open chat</span>
                  </a>
                </li>
              ))}
            </ul>
          ) : null}
        </section>

        <section className="panel new-collection" aria-labelledby="new-collection-heading">
          <h1 id="new-collection-heading">New collection</h1>
          <p className="lead">
            Group related files, tell the assistant how to answer, and index them for search.
          </p>
          <form onSubmit={handleSubmit}>
            <fieldset>
              <legend>About</legend>
              <label>
                Title
                <input
                  required
                  maxLength={200}
                  placeholder="Quarterly reports 2026"
                  value={form.title}
                  onChange={(event) => setForm({ ...form, title: event.target.value })}
                />
              </label>
              <label>
                Description
                <textarea
                  maxLength={2000}
                  placeholder="What these documents are and who they are for"
                  value={form.description}
                  onChange={(event) => setForm({ ...form, description: event.target.value })}
                />
              </label>
            </fieldset>

            <fieldset>
              <legend>How answers read</legend>
              <label>
                Instructions
                <textarea
                  maxLength={8000}
                  placeholder="For example: quote figures in euros and name the report year"
                  value={form.instructions}
                  onChange={(event) => setForm({ ...form, instructions: event.target.value })}
                />
              </label>
              <div className="field-row">
                <label>
                  Answer format
                  <select
                    value={form.format}
                    onChange={(event) =>
                      setForm({ ...form, format: event.target.value as CollectionForm["format"] })
                    }
                  >
                    <option value="auto">Let the model choose</option>
                    <option value="prose">Short paragraphs</option>
                    <option value="bullets">Bulleted list</option>
                  </select>
                </label>
                <label>
                  Answer length
                  <select
                    value={form.length}
                    onChange={(event) =>
                      setForm({ ...form, length: event.target.value as CollectionForm["length"] })
                    }
                  >
                    <option value="brief">Brief (2-3 sentences)</option>
                    <option value="standard">Standard</option>
                    <option value="detailed">Detailed</option>
                  </select>
                </label>
              </div>
            </fieldset>

            <fieldset>
              <legend>Files</legend>
              <label className="file-picker">
                <input
                  name="files"
                  type="file"
                  multiple
                  onChange={handlePick}
                  className="visually-hidden"
                />
                <span className="file-picker-title">Choose files</span>
                <span className="file-picker-hint">
                  PDF, scans, text, or tables. Pick more than once to add more.
                </span>
              </label>
              {picked.length > 0 ? (
                <ul className="picked-list" aria-label="Selected files">
                  {picked.map((file, index) => (
                    <li key={`${file.name}:${file.size}:${file.lastModified}`}>
                      <span className="file-name">{file.name}</span>
                      <button
                        type="button"
                        className="button-quiet"
                        onClick={() => removePicked(index)}
                        aria-label={`Remove ${file.name}`}
                      >
                        Remove
                      </button>
                    </li>
                  ))}
                </ul>
              ) : null}
            </fieldset>

            <button type="submit" className="button-primary" disabled={busy}>
              {busy ? "Creating and indexing…" : "Create and index"}
            </button>
          </form>

          {error ? <p role="alert">{error}</p> : null}

          {rows.length > 0 ? (
            <ul className="status-list" aria-label="Upload status">
              {rows.map((row, index) => (
                <li key={index} className={`status-row state-${row.state}`}>
                  <span className="status-dot" aria-hidden="true" />
                  <span className="file-name">{row.name}</span>
                  <span className="status-message">{row.message}</span>
                  <span className="status-pill">{row.state}</span>
                </li>
              ))}
            </ul>
          ) : null}

          {chatCollectionId ? (
            <a className="button-secondary open-chat" href={`/chat?collection=${chatCollectionId}`}>
              Open chat for this collection
            </a>
          ) : null}
        </section>
      </div>
    </div>
  );
}
