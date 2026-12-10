/**
 * The shape of the app's left menu: three workspaces (ways to ask one collection) and the list of
 * collections. These helpers build the links; the menu itself is components/studio-shell.tsx.
 */

export type Mode = "ask" | "documents" | "research";

export interface Workspace {
  mode: Mode;
  label: string;
  path: string;
}

// The three ways into a collection, in menu order. Documents is the custom RAG chat.
export const WORKSPACES: Workspace[] = [
  { mode: "ask", label: "Unified ask", path: "/ask" },
  { mode: "documents", label: "Custom RAG", path: "/chat" },
  { mode: "research", label: "Query Mesh", path: "/research" },
];

/** The link to a workspace page for one collection; the bare path when there is no collection. */
export function workspaceHref(path: string, collectionId: string): string {
  return collectionId ? `${path}?collection=${encodeURIComponent(collectionId)}` : path;
}

/** The collection the workspace links open: the selected one, else the first listed, else none. */
export function targetCollection(selected: string, collections: { id: string }[]): string {
  return selected || collections[0]?.id || "";
}

/** The path a collection link opens: the page you are on, or Unified ask from the home page. */
export function collectionPath(current: Mode | null): string {
  return WORKSPACES.find((workspace) => workspace.mode === current)?.path ?? "/ask";
}
