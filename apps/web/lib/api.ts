/**
 * HTTP calls from the browser to the FastAPI service. Each call returns parsed JSON or
 * throws an Error whose message is safe to show to the user.
 */

import { authedFetch } from "./auth";
import type { IngestResult, JobStatus, UploadResult } from "./upload-state";

/** A passage as returned by the API. Text is a snapshot taken when the answer was saved. */
export interface PassageView {
  chunk_id: string;
  document_id: string;
  filename: string;
  page: number;
  text: string;
  score: number;
}

/** A cited passage. The source_id matches the [n] marker in the answer text. */
export interface CitedPassage {
  source_id: number;
  passage: PassageView;
  rerank_score: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: CitedPassage[];
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
}

export interface ConversationDetail {
  id: string;
  title: string;
  messages: ChatMessage[];
}

export const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export type AnswerFormat = "auto" | "prose" | "bullets";
export type AnswerLength = "brief" | "standard" | "detailed";

export interface CollectionForm {
  title: string;
  description: string;
  instructions: string;
  format: AnswerFormat;
  length: AnswerLength;
  /** QueryMesh may answer over this collection and add arXiv papers to it. */
  research: boolean;
}

/**
 * Return the workspace ID from the build-time setting, trimmed. Empty means it was not set.
 * Milestone 2 replaces this with the signed-in user's workspace.
 */
export function resolveWorkspaceId(value: string | undefined): string {
  return (value ?? "").trim();
}

/** Return the API base URL, from the build-time public setting when one is provided. */
export function apiBase(): string {
  return process.env.NEXT_PUBLIC_API_BASE_URL || DEFAULT_API_BASE;
}

/** Read the `detail` field from a FastAPI error body, or fall back to the status code. */
export async function errorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // Body was not JSON. Use the generic message below.
  }
  return `Request failed (${response.status}).`;
}

/** Send a request and parse the JSON response, or throw with a readable message. */
async function requestJson<T>(url: string, init: RequestInit): Promise<T> {
  const response = await authedFetch(url, init);
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  return (await response.json()) as T;
}

/** Create a collection in the given workspace. Returns the new collection ID. */
export async function createCollection(
  base: string,
  workspaceId: string,
  form: CollectionForm,
): Promise<{ id: string }> {
  return requestJson<{ id: string }>(`${base}/workspaces/${workspaceId}/collections`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      title: form.title,
      description: form.description,
      instructions: form.instructions,
      response_preferences: { format: form.format, length: form.length },
      research: form.research,
    }),
  });
}

/** Upload PDFs in one request. The API returns one result per file, in the same order. */
export async function uploadFiles(
  base: string,
  collectionId: string,
  files: File[],
): Promise<UploadResult[]> {
  const body = new FormData();
  for (const file of files) {
    body.append("files", file, file.name);
  }
  return requestJson<UploadResult[]>(`${base}/collections/${collectionId}/uploads`, {
    method: "POST",
    body,
  });
}

/** Queue indexing for one stored upload. One request per file keeps failures per file. */
export async function ingestUpload(
  base: string,
  collectionId: string,
  uploadId: string,
  filename: string,
): Promise<IngestResult> {
  const results = await requestJson<IngestResult[]>(
    `${base}/collections/${collectionId}/documents/ingest`,
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ documents: [{ upload_id: uploadId, filename }] }),
    },
  );
  return results[0];
}

/** A collection as listed for its workspace. */
export interface CollectionSummary {
  id: string;
  workspace_id: string;
  title: string;
  /** True when QueryMesh may answer over the collection and add arXiv papers to it. */
  research: boolean;
}

/** List the workspace's collections, newest first. Returns an empty list when the ID is blank. */
export async function listCollections(
  base: string,
  workspaceId: string,
): Promise<CollectionSummary[]> {
  if (!workspaceId) {
    return [];
  }
  return requestJson<CollectionSummary[]>(`${base}/workspaces/${workspaceId}/collections`, {});
}

/** Return the title of one collection in the workspace, or "" when it is not listed. */
export async function collectionTitle(
  base: string,
  workspaceId: string,
  collectionId: string,
): Promise<string> {
  const collections = await listCollections(base, workspaceId);
  return collections.find((collection) => collection.id === collectionId)?.title ?? "";
}

/** The title and research flag of one collection; blank and false when it is not listed. */
export async function collectionInfo(
  base: string,
  workspaceId: string,
  collectionId: string,
): Promise<{ title: string; research: boolean }> {
  const collections = await listCollections(base, workspaceId);
  const found = collections.find((collection) => collection.id === collectionId);
  return { title: found?.title ?? "", research: found?.research ?? false };
}

/** Turn the collection's research flag on or off. Owners and editors only. */
export async function setCollectionResearch(
  base: string,
  collectionId: string,
  research: boolean,
): Promise<CollectionSummary> {
  return requestJson<CollectionSummary>(`${base}/collections/${collectionId}/research`, {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ research }),
  });
}

/** One table query the API ran for an answer: the SQL as written and its result. */
export interface ExecutedQuery {
  sql: string;
  columns: string[];
  rows: unknown[][];
}

/** The answer of /ask: the text, its cited passages, and the route that produced it. */
export interface AskAnswer {
  answer: string;
  sources: CitedPassage[];
  route: string | null;
  executed_sql: ExecutedQuery[] | null;
}

/** Ask one question through the router (no streaming, nothing saved) and return the route too. */
export async function askCollection(
  base: string,
  collectionId: string,
  query: string,
): Promise<AskAnswer> {
  return requestJson<AskAnswer>(`${base}/collections/${collectionId}/ask?include_sql=true`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ query }),
  });
}

/** List the user's saved conversations in the collection, newest first. */
export async function listConversations(
  base: string,
  collectionId: string,
): Promise<ConversationSummary[]> {
  return requestJson<ConversationSummary[]>(`${base}/collections/${collectionId}/conversations`, {});
}

/** Load one conversation with its messages and citations. */
export async function getConversation(
  base: string,
  collectionId: string,
  conversationId: string,
): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>(
    `${base}/collections/${collectionId}/conversations/${conversationId}`,
    {},
  );
}

/** URL of a stored original, opened in a new tab at the cited page. */
export function originalUrl(
  base: string,
  collectionId: string,
  documentId: string,
  page: number,
): string {
  return `${base}/collections/${collectionId}/documents/${documentId}/original#page=${page}`;
}

/**
 * Open the cited page of a stored original in a new tab. A plain link cannot carry the bearer
 * token, so the file is fetched with it and shown from a blob URL. Throws with a readable message.
 */
export async function openOriginal(
  base: string,
  collectionId: string,
  documentId: string,
  page: number,
): Promise<void> {
  const tab = window.open("", "_blank");
  if (tab) {
    tab.opener = null;
  }
  const response = await authedFetch(originalUrl(base, collectionId, documentId, page));
  if (!response.ok) {
    tab?.close();
    throw new Error(await errorMessage(response));
  }
  const blobUrl = URL.createObjectURL(await response.blob());
  if (tab) {
    tab.location.href = `${blobUrl}#page=${page}`;
  }
}

/** Read the status of one ingest job. The upload page polls this until the file finishes. */
export async function getJob(
  base: string,
  collectionId: string,
  jobId: string,
): Promise<JobStatus> {
  return requestJson<JobStatus>(`${base}/collections/${collectionId}/jobs/${jobId}`, {});
}

/** A document of a collection with its indexing state. */
export interface DocumentView {
  document_id: string;
  filename: string;
  status: "queued" | "processing" | "ready" | "failed";
  error_message: string | null;
  updated_at: string;
}

/** List the collection's documents with their indexing status, newest change first. */
export async function listDocuments(base: string, collectionId: string): Promise<DocumentView[]> {
  return requestJson<DocumentView[]>(`${base}/collections/${collectionId}/documents`, {});
}

/** Index one stored document again from its original. Returns the new job. */
export async function reingestDocument(
  base: string,
  collectionId: string,
  documentId: string,
): Promise<IngestResult> {
  return requestJson<IngestResult>(
    `${base}/collections/${collectionId}/documents/${documentId}/reingest`,
    { method: "POST" },
  );
}

/** Delete one document with its text, tables, and stored file. The API answers 204. */
export async function deleteDocument(
  base: string,
  collectionId: string,
  documentId: string,
): Promise<void> {
  const response = await authedFetch(
    `${base}/collections/${collectionId}/documents/${documentId}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
}

/** Delete a whole collection with its documents, text, tables, and conversations (204). */
export async function deleteCollection(base: string, collectionId: string): Promise<void> {
  const response = await authedFetch(`${base}/collections/${collectionId}`, { method: "DELETE" });
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
}

/** A collection's embedding model, the models on offer, and the progress of a change. */
export interface EmbeddingProfileView {
  profile: string;
  options: string[];
  target: string | null;
  status: string | null;
  done: number;
  total: number;
}

/** Read the collection's embedding model and the progress of a change to another. */
export async function getEmbeddingProfile(
  base: string,
  collectionId: string,
): Promise<EmbeddingProfileView> {
  const response = await authedFetch(`${base}/collections/${collectionId}/embedding-profile`);
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  return (await response.json()) as EmbeddingProfileView;
}

/** Rebuild the collection's vectors with another embedding model (202; runs in the background). */
export async function changeEmbeddingProfile(
  base: string,
  collectionId: string,
  profile: string,
): Promise<EmbeddingProfileView> {
  const response = await authedFetch(`${base}/collections/${collectionId}/embedding-profile`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile }),
  });
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  return (await response.json()) as EmbeddingProfileView;
}

/** Delete one of the user's conversations. The API answers 204 with no body. */
export async function deleteConversation(
  base: string,
  collectionId: string,
  conversationId: string,
): Promise<void> {
  const response = await authedFetch(
    `${base}/collections/${collectionId}/conversations/${conversationId}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
}
