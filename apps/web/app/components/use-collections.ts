"use client";

import { useEffect, useState } from "react";

import { type CollectionSummary, apiBase, listCollections, resolveWorkspaceId } from "../../lib/api";

/**
 * The workspace's collections for the left menu. A failed load leaves the list empty (the menu
 * still works); `reloadKey` changes to load again, for example after a collection is created.
 */
export function useCollections(reloadKey: number): CollectionSummary[] {
  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  useEffect(() => {
    const workspaceId = resolveWorkspaceId(process.env.NEXT_PUBLIC_WORKSPACE_ID);
    listCollections(apiBase(), workspaceId)
      .then(setCollections)
      .catch(() => setCollections([]));
  }, [reloadKey]);
  return collections;
}
