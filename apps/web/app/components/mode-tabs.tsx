/**
 * The two modes of a collection, as a pair of links at the top of the sidebar: Documents (the
 * chat over the documents and tables) and Research (QueryMesh over the papers).
 */

export type Mode = "documents" | "research";

/** Links to the chat and the research page of one collection, with the current one marked. */
export function ModeTabs({ collectionId, current }: { collectionId: string; current: Mode }) {
  const query = `?collection=${encodeURIComponent(collectionId)}`;
  return (
    <nav className="mode-tabs" aria-label="Mode">
      <a
        href={`/chat${query}`}
        aria-current={current === "documents" ? "page" : undefined}
      >
        Documents
      </a>
      <a
        href={`/research${query}`}
        aria-current={current === "research" ? "page" : undefined}
      >
        Research
      </a>
    </nav>
  );
}
