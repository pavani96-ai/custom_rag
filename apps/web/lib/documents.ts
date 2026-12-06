/** Pure helpers for the documents panel, so they can be tested without a browser. */

import type { DocumentView } from "./api";

/** A document can be indexed again unless it is already queued or running. */
export function canReingest(document: DocumentView): boolean {
  return document.status === "ready" || document.status === "failed";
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
