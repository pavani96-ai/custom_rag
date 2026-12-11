/**
 * Helpers for the Unified ask page: one question goes to the custom RAG (through the router) and
 * to QueryMesh at the same time. These turn their results into the lines the page shows.
 */

import type { AskAnswer, CitedPassage } from "./api";
import {
  ASK_RUNS_KEY_PREFIX,
  type ConversationStorage,
  MAX_STORED_RUNS,
  type ResearchDone,
  type ResearchStatus,
  browserStorage,
} from "./research-stream";

/** One side of a run: still working, finished with a value, or failed with a message. */
export type Side<T> =
  | { state: "working" }
  | { state: "done"; value: T }
  | { state: "error"; message: string };

/** One question of this session with both sides' progress. */
export interface AskRun {
  id: number;
  question: string;
  rag: Side<AskAnswer>;
  statuses: ResearchStatus[];
  mesh: Side<ResearchDone>;
  startedAt: number;
  elapsedMs: number | null;
}

/** True when a parsed value has the fields of a finished ask run. */
function isStoredAskRun(value: unknown): value is AskRun {
  const run = value as Partial<AskRun> | null;
  const sides = [run?.rag, run?.mesh];
  return (
    typeof run === "object" &&
    run !== null &&
    typeof run.id === "number" &&
    typeof run.question === "string" &&
    Array.isArray(run.statuses) &&
    sides.every((side) => side?.state === "done" || side?.state === "error")
  );
}

/** The collection's finished ask runs kept for this tab (oldest first); empty when none. */
export function loadAskRuns(
  collectionId: string,
  storage: ConversationStorage | null = browserStorage(),
): AskRun[] {
  try {
    const raw = storage?.getItem(ASK_RUNS_KEY_PREFIX + collectionId) ?? "[]";
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(isStoredAskRun) : [];
  } catch {
    return [];
  }
}

/**
 * Keep the collection's latest finished ask runs for this tab, so leaving the page and coming
 * back shows them again. A run with a side still working is not kept; a full storage drops the
 * oldest runs until it fits.
 */
export function saveAskRuns(
  collectionId: string,
  runs: AskRun[],
  storage: ConversationStorage | null = browserStorage(),
): void {
  const key = ASK_RUNS_KEY_PREFIX + collectionId;
  let kept = runs.filter(isStoredAskRun).slice(-MAX_STORED_RUNS);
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

// What each route is called on the page. The key is the route name the API sends.
const ROUTE_LABELS: Record<string, string> = {
  hybrid: "Hybrid search",
  sql: "Table query (SQL)",
  summary: "Document summary",
  multistep: "Multi-step plan",
  off_topic: "Off topic",
  small_talk: "Small talk",
  blocked: "Blocked",
};

/** The route chip text for an answer's route; "Not routed" when the API sent none. */
export function routeLabel(route: string | null): string {
  return (route && ROUTE_LABELS[route]) || "Not routed";
}

/** The SQL the answer ran, one statement per query; empty when no table query ran. */
export function sqlStatements(answer: AskAnswer): string[] {
  return (answer.executed_sql ?? []).map((query) => query.sql);
}

/** One line per distinct cited passage, "file, p. N", in the order first cited. */
export function sourceLines(sources: CitedPassage[]): string[] {
  const lines = sources.map(({ passage }) => `${passage.filename}, p. ${passage.page}`);
  return [...new Set(lines)];
}

/** The distinct files among the cited passages, with how many passages each one supplied. */
export function papersCited(
  sources: { filename: string }[],
): { filename: string; passages: number }[] {
  const counts = new Map<string, number>();
  sources.forEach(({ filename }) => counts.set(filename, (counts.get(filename) ?? 0) + 1));
  return [...counts].map(([filename, passages]) => ({ filename, passages }));
}

/** The line under the answers: how many sources each side cited. */
export function sourceTally(rag: number, mesh: number): string {
  return `Sources: ${rag} via RAG, ${mesh} via Mesh`;
}

/** The note while a run is unfinished: names the side or sides still working. */
export function waitingNote(ragWorking: boolean, meshWorking: boolean): string {
  if (ragWorking && meshWorking) {
    return "Waiting for both sides…";
  }
  return ragWorking ? "Waiting for Custom RAG…" : "Waiting for Query Mesh…";
}
