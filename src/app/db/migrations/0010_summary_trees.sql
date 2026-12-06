-- Summary tree per document, built once after indexing (rag/summary_tree/build.py).
--
-- summary_trees holds one row per document: build status and the cache identity (a hash of the
-- ordered chunk IDs and texts, the model, and the prompt version). A build with the same
-- identity reuses the stored tree with no model calls. summary_tree_nodes holds the nodes:
-- level 1 summarizes consecutive chunks, each higher level summarizes consecutive nodes of the
-- level below, and the top level has one node (the document summary). first_chunk and
-- last_chunk are 0-based chunk positions in document order. Deleting a document removes both.

CREATE TABLE summary_trees (
    document_id UUID PRIMARY KEY REFERENCES documents (id) ON DELETE CASCADE,
    collection_id UUID NOT NULL REFERENCES collections (id) ON DELETE CASCADE,
    identity TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('building', 'ready', 'failed')),
    levels INTEGER NOT NULL DEFAULT 0,
    node_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE summary_tree_nodes (
    document_id UUID NOT NULL REFERENCES summary_trees (document_id) ON DELETE CASCADE,
    level INTEGER NOT NULL CHECK (level >= 1),
    position INTEGER NOT NULL CHECK (position >= 0),
    first_chunk INTEGER NOT NULL,
    last_chunk INTEGER NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (document_id, level, position)
);
