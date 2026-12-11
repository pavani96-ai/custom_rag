"use client";

/**
 * The app frame: a dark menu on the left (Knowledge Studio, the three workspaces, the
 * collections) and the page beside it. Replaces the Documents/Research tab pair.
 */

import type { ReactNode } from "react";

import {
  type Mode,
  WORKSPACES,
  collectionPath,
  targetCollection,
  workspaceHref,
} from "../../lib/studio";
import { AccountBar } from "./auth-gate";
import { useCollections } from "./use-collections";

interface StudioShellProps {
  /** The open collection's ID, or "" on the home page. */
  collectionId: string;
  /** The workspace page being shown, or null on the home page. */
  current: Mode | null;
  /** Change to reload the collection list (after creating a collection). */
  reloadKey?: number;
  children: ReactNode;
}

/** The left menu: workspaces, then collections, each a vertical list of links. */
function StudioNav({ collectionId, current, reloadKey = 0 }: Omit<StudioShellProps, "children">) {
  const collections = useCollections(reloadKey);
  const target = targetCollection(collectionId, collections);
  const path = collectionPath(current);
  return (
    <aside className="studio-nav" aria-label="Menu">
      <a className="studio-brand" href="/">
        Knowledge Studio
      </a>
      <nav aria-label="Workspaces">
        <p className="studio-label">Workspaces</p>
        {WORKSPACES.map((workspace) => (
          <a
            key={workspace.mode}
            className="studio-item"
            href={workspaceHref(workspace.path, target)}
            aria-current={current === workspace.mode ? "page" : undefined}
          >
            {workspace.label}
          </a>
        ))}
      </nav>
      <nav aria-label="Collections">
        <p className="studio-label">Collections</p>
        {collections.map((collection) => (
          <a
            key={collection.id}
            className="studio-item"
            href={workspaceHref(path, collection.id)}
            aria-current={collection.id === collectionId && current ? "page" : undefined}
            title={collection.title}
          >
            {collection.title}
          </a>
        ))}
        <a className="studio-item studio-new" href="/" aria-current={current ? undefined : "page"}>
          + New collection
        </a>
      </nav>
      <AccountBar />
    </aside>
  );
}

/** The menu beside the page. The page keeps its own scrolling inside its column. */
export function StudioShell({ children, ...nav }: StudioShellProps) {
  return (
    <div className="studio">
      <StudioNav {...nav} />
      <div className="studio-body">{children}</div>
    </div>
  );
}
