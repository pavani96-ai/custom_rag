/**
 * Helpers for the Unified ask page: one question goes to the custom RAG (through the router) and
 * to QueryMesh at the same time. These turn their results into the lines the page shows.
 */

import type { AskAnswer, CitedPassage } from "./api";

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
