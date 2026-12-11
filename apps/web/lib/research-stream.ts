/**
 * Reads a QueryMesh research run. The gateway sends server-sent events in the same framing as
 * chat (`status`, `done`, `error`), so the frame parser of chat-stream.ts is reused. Design:
 * docs/design-research-ui.md.
 */

import type { CitedPassage } from "./api";
import { errorMessage } from "./api";
import { authedFetch, handleUnauthorized } from "./auth";
import { type StreamEvent, parseFrames } from "./chat-stream";

export const DEFAULT_GATEWAY_URL = "http://127.0.0.1:8100";

export type ResearchStep =
  | "start"
  | "classify"
  | "lookup"
  | "retrieve"
  | "grade"
  | "rewrite"
  | "discover"
  | "synthesize";

/** A finished step and the one that runs next. `text` is safe to show: counts only. */
export interface ResearchStatus {
  step: ResearchStep;
  text: string;
  next: ResearchStep;
  /** Passages found so far, set after a search or a grade; null for other steps. */
  found: number | null;
  /** Passages the grader kept, set after a grade; null for other steps. */
  kept: number | null;
}

/** One passage the answer cites. `text` is the passage itself, shown in the source panel. */
export interface ResearchCitation {
  marker: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page: number;
  text: string;
}

export interface ResearchDone {
  answer: string;
  citations: ResearchCitation[];
  /** The cap that stopped the run (for example "rewrites"), or null when it finished. */
  limited_by: string | null;
  trace_id: string;
  /** Send this with the next question so the run keeps the conversation's history. */
  conversation_id?: string;
}

export interface ResearchHandlers {
  onStatus: (status: ResearchStatus) => void;
  onDone: (done: ResearchDone) => void;
}

/** One line of the run timeline: a finished step, or the step that is running now. */
export interface TimelineLine {
  key: string;
  label: string;
  state: "done" | "working";
  found: number | null;
  kept: number | null;
}

// What a step is called while it runs; its finished text comes from the gateway.
export const WORKING_LABELS: Record<ResearchStep, string> = {
  start: "Starting the research run",
  classify: "Checking the type of question",
  lookup: "Asking the collection",
  retrieve: "Searching the papers",
  grade: "Checking the passages",
  rewrite: "Writing a new search",
  discover: "Looking for new papers on arXiv",
  synthesize: "Writing the answer",
};

export const EXAMPLE_QUESTIONS = [
  "What problem does each paper in this collection try to solve?",
  "How do the retrieval methods in these papers differ?",
  "Which paper reports the strongest result, and on what benchmark?",
];

/** The gateway's base URL, from the build-time public setting when one is provided. */
export function gatewayBase(): string {
  return process.env.NEXT_PUBLIC_QUERYMESH_URL || DEFAULT_GATEWAY_URL;
}

/**
 * The timeline for the statuses received so far: one done line per finished step, then (while the
 * run is going) one working line for the step that runs next.
 */
export function timelineLines(statuses: ResearchStatus[], running: boolean): TimelineLine[] {
  const lines: TimelineLine[] = statuses.map((status, index) => ({
    key: `${index}-${status.step}`,
    label: status.text,
    state: "done",
    found: status.found,
    kept: status.kept,
  }));
  const last = statuses[statuses.length - 1];
  if (running && last) {
    lines.push({
      key: `${statuses.length}-${last.next}`,
      label: WORKING_LABELS[last.next],
      state: "working",
      found: null,
      kept: null,
    });
  } else if (running) {
    lines.push({
      key: "0-start",
      label: WORKING_LABELS.start,
      state: "working",
      found: null,
      kept: null,
    });
  }
  return lines;
}

/** The last grade of a run: how many passages were found and how many the grader kept. */
export function lastGrade(statuses: ResearchStatus[]): { found: number; kept: number } | null {
  for (let index = statuses.length - 1; index >= 0; index -= 1) {
    const { found, kept } = statuses[index];
    if (found !== null && kept !== null) {
      return { found, kept };
    }
  }
  return null;
}

/** The Query Mesh card's chip: what the grader kept, plus "none cited" when the answer cites nothing. */
export function meshChip(grade: { found: number; kept: number } | null, cited: number): string {
  if (grade === null) {
    return "Done";
  }
  const kept = `Kept ${grade.kept} of ${grade.found}`;
  return cited === 0 ? `${kept} · none cited` : kept;
}

/** The answer's citations in the shape the chat's answer text and source panel use. */
export function citedPassages(done: ResearchDone): CitedPassage[] {
  return done.citations.map((citation) => ({
    source_id: citation.marker,
    rerank_score: 0,
    passage: {
      chunk_id: citation.chunk_id,
      document_id: citation.document_id,
      filename: citation.filename,
      page: citation.page,
      text: citation.text,
      score: 0,
    },
  }));
}

/** What to tell the user when a cap stopped the run. The service's own cap name selects the text. */
export function limitNote(limitedBy: string | null): string | null {
  if (limitedBy === null) {
    return null;
  }
  if (limitedBy === "blocked" || limitedBy === "not_research") {
    return null; // the answer text already says why the question was not run
  }
  if (limitedBy === "papers") {
    return "New papers were queued for ingestion. Ask again once they are indexed.";
  }
  if (limitedBy === "rewrites") {
    return "This run stopped at its rewrite limit; the answer uses the passages found so far.";
  }
  return `This run stopped at its ${limitedBy} limit; the answer uses the passages found so far.`;
}

/** Send one event to the matching handler. An `error` event becomes a thrown Error. */
export function dispatchResearchEvent(event: StreamEvent, handlers: ResearchHandlers): void {
  const { data } = event;
  if (event.event === "status") {
    handlers.onStatus(data as unknown as ResearchStatus);
  } else if (event.event === "done") {
    handlers.onDone(data as unknown as ResearchDone);
  } else if (event.event === "error") {
    // The gateway sends the RAG's refusal of the token as status 401 (or 403) in the event.
    handleUnauthorized(Number(data.status ?? 0));
    throw new Error(String(data.detail ?? "The research run could not be completed."));
  }
}

/** sessionStorage key prefix of a collection's QueryMesh conversation ID. */
export const CONVERSATION_KEY_PREFIX = "knowledge-studio.mesh-conversation.";
const CONVERSATION_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** The part of `Storage` the conversation helpers use (sessionStorage, or a fake in tests). */
export interface ConversationStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/** The browser's sessionStorage, or null where it is missing or blocked. */
export function browserStorage(): KeyedStorage | null {
  try {
    return typeof sessionStorage === "undefined" ? null : sessionStorage;
  } catch {
    return null;
  }
}

/**
 * The collection's conversation ID kept for this browser tab, or undefined. It survives the
 * sign-in screen that an expired token brings up, so the same conversation carries on after
 * signing in again.
 */
export function loadConversation(
  collectionId: string,
  storage: ConversationStorage | null = browserStorage(),
): string | undefined {
  const stored = storage?.getItem(CONVERSATION_KEY_PREFIX + collectionId) ?? null;
  return stored !== null && CONVERSATION_ID.test(stored) ? stored : undefined;
}

/** Keep the collection's conversation ID for this browser tab. */
export function saveConversation(
  collectionId: string,
  conversationId: string,
  storage: ConversationStorage | null = browserStorage(),
): void {
  storage?.setItem(CONVERSATION_KEY_PREFIX + collectionId, conversationId);
}

/** Forget the collection's conversation ID, so the next question starts a new conversation. */
export function clearConversation(
  collectionId: string,
  storage: ConversationStorage | null = browserStorage(),
): void {
  storage?.removeItem(CONVERSATION_KEY_PREFIX + collectionId);
}

/** One question of a research session with its steps so far and, when finished, its answer. */
export interface ResearchRun {
  id: number;
  question: string;
  statuses: ResearchStatus[];
  done: ResearchDone | null;
  startedAt: number;
  elapsedMs: number | null;
}

/** sessionStorage key prefix of a collection's finished runs (owner, 2026-12-11). */
export const RUNS_KEY_PREFIX = "knowledge-studio.mesh-runs.";
/** sessionStorage key prefix of a collection's finished Unified ask runs (owner, 2026-12-11). */
export const ASK_RUNS_KEY_PREFIX = "knowledge-studio.ask-runs.";
/** A tab keeps this many of the latest finished runs; older ones drop off. */
export const MAX_STORED_RUNS = 20;

/** `Storage` with the two members needed to find every key (sessionStorage, or a fake). */
export interface KeyedStorage extends ConversationStorage {
  readonly length: number;
  key(index: number): string | null;
}

/** True when a parsed value has the fields of a finished run. */
function isStoredRun(value: unknown): value is ResearchRun {
  const run = value as Partial<ResearchRun> | null;
  return (
    typeof run === "object" &&
    run !== null &&
    typeof run.id === "number" &&
    typeof run.question === "string" &&
    Array.isArray(run.statuses) &&
    typeof run.done === "object" &&
    run.done !== null &&
    typeof run.done.answer === "string" &&
    Array.isArray(run.done.citations)
  );
}

/** The collection's finished runs kept for this tab (oldest first); empty when none or unreadable. */
export function loadRuns(
  collectionId: string,
  storage: ConversationStorage | null = browserStorage(),
): ResearchRun[] {
  try {
    const parsed: unknown = JSON.parse(storage?.getItem(RUNS_KEY_PREFIX + collectionId) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter(isStoredRun) : [];
  } catch {
    return [];
  }
}

/**
 * Keep the collection's latest finished runs for this tab so the list and answers survive a
 * reload. A run still working is not kept. A full storage drops the oldest runs until it fits.
 */
export function saveRuns(
  collectionId: string,
  runs: ResearchRun[],
  storage: ConversationStorage | null = browserStorage(),
): void {
  const key = RUNS_KEY_PREFIX + collectionId;
  let kept = runs.filter((run) => run.done !== null).slice(-MAX_STORED_RUNS);
  while (kept.length > 0) {
    try {
      storage?.setItem(key, JSON.stringify(kept));
      return;
    } catch {
      kept = kept.slice(1);
    }
  }
  storage?.removeItem(key);
}

/** Forget every collection's conversation ID and kept runs (sign-out). */
export function forgetResearchSession(storage: KeyedStorage | null = browserStorage()): void {
  const keys: string[] = [];
  for (let index = 0; storage && index < storage.length; index += 1) {
    const key = storage.key(index);
    if (
      key?.startsWith(RUNS_KEY_PREFIX) ||
      key?.startsWith(ASK_RUNS_KEY_PREFIX) ||
      key?.startsWith(CONVERSATION_KEY_PREFIX)
    ) {
      keys.push(key);
    }
  }
  keys.forEach((key) => storage?.removeItem(key));
}

/** Ask one research question and stream its run. Resolves after the stream ends. */
export async function streamResearch(
  base: string,
  body: { query: string; collection_id: string; conversation_id?: string },
  handlers: ResearchHandlers,
): Promise<void> {
  let response: Response;
  try {
    response = await authedFetch(`${base}/query/stream`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The research service is not reachable. Documents mode still works.");
  }
  if (!response.ok || !response.body) {
    throw new Error(await errorMessage(response));
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseFrames(buffer);
    buffer = parsed.rest;
    parsed.events.forEach((event) => dispatchResearchEvent(event, handlers));
  }
  parseFrames(`${buffer}\n\n`).events.forEach((event) => dispatchResearchEvent(event, handlers));
}
