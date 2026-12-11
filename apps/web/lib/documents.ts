/** Pure helpers for the documents panel, so they can be tested without a browser. */

import type { DocumentView } from "./api";
import type { IngestResult, UploadResult } from "./upload-state";

/** A document can be indexed again unless it is already queued or running. */
export function canReingest(document: DocumentView): boolean {
  return document.status === "ready" || document.status === "failed";
}

/** A document can be deleted unless it is queued or running (the API refuses those). */
export function canDelete(document: DocumentView): boolean {
  return canReingest(document);
}

/** The question asked before a delete; the delete cannot be undone. */
export function deleteConfirmation(filename: string): string {
  return `Delete "${filename}"? Its text, tables, and stored file are removed from this collection. This cannot be undone.`;
}

/** The question asked before a whole collection is deleted; it cannot be undone. */
export function collectionDeleteConfirmation(): string {
  return "Delete this whole collection? Every document, its text and tables, and all conversations are removed. This cannot be undone.";
}

/** True while any document is still being indexed, so the panel keeps refreshing. */
export function anyInProgress(documents: DocumentView[]): boolean {
  return documents.some((document) => !canReingest(document));
}

/** A short label for a document's status. */
export function statusLabel(document: DocumentView): string {
  if (document.status === "failed" && document.error_message) {
    return `failed: ${document.error_message}`;
  }
  return document.status;
}

/** The two API calls that add files to a collection, passed in so tests can stub them. */
export interface AddFilesApi {
  uploadFiles: (base: string, collectionId: string, files: File[]) => Promise<UploadResult[]>;
  ingestUpload: (
    base: string,
    collectionId: string,
    uploadId: string,
    filename: string,
  ) => Promise<IngestResult>;
}

/** Queue one stored upload for indexing and return a problem message, or null when queued. */
async function queueOne(
  api: AddFilesApi,
  base: string,
  collectionId: string,
  result: UploadResult,
): Promise<string | null> {
  if (result.status !== "stored" || !result.upload_id) {
    return `${result.filename}: ${result.error ?? "upload failed."}`;
  }
  try {
    const queued = await api.ingestUpload(base, collectionId, result.upload_id, result.filename);
    return queued.status === "duplicate" ? `${result.filename}: already in this collection.` : null;
  } catch (caught) {
    const reason = caught instanceof Error ? caught.message : "indexing could not start.";
    return `${result.filename}: ${reason}`;
  }
}

/**
 * Upload files into an existing collection and queue each stored one for indexing.
 * Returns one message per file that was not queued; an empty list means every file was queued.
 */
export async function addFilesToCollection(
  api: AddFilesApi,
  base: string,
  collectionId: string,
  files: File[],
): Promise<string[]> {
  const results = await api.uploadFiles(base, collectionId, files);
  const problems: string[] = [];
  for (const result of results) {
    const problem = await queueOne(api, base, collectionId, result);
    if (problem) {
      problems.push(problem);
    }
  }
  return problems;
}

/** One line for the embedding-model change: what runs, its progress, or that it failed. */
export function embeddingStatusLine(view: {
  target: string | null;
  status: string | null;
  done: number;
  total: number;
}): string {
  if (view.status === "running") {
    return `Rebuilding vectors for ${view.target}: ${view.done} of ${view.total} passages.`;
  }
  if (view.status === "failed") {
    return `The change to ${view.target} failed. The collection still uses its earlier model.`;
  }
  return "";
}

/** The text asked before a change of embedding model starts (it calls the model for every passage). */
export function embeddingChangeConfirmation(profile: string): string {
  return `Rebuild this collection's vectors with ${profile}? It embeds every passage again, which uses model credits. Documents cannot be indexed until it finishes.`;
}
