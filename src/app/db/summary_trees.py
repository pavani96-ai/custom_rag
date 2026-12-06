"""PostgreSQL access for document summary trees (migration 0010). All queries are parameterized."""

import psycopg

from app.rag.summary_tree.build import TreeNode, choose_level


def stored_identity(conn: psycopg.Connection, document_id: str) -> str | None:
    """Return the identity of the document's ready tree, or None when there is none."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT identity FROM summary_trees WHERE document_id = %s AND status = 'ready'",
            (document_id,),
        )
        row = cur.fetchone()
    return row[0] if row else None


def mark_building(
    conn: psycopg.Connection, document_id: str, collection_id: str, identity: str
) -> None:
    """Create or reset the tree row as building with the new identity."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO summary_trees (document_id, collection_id, identity, status)
            VALUES (%s, %s, %s, 'building')
            ON CONFLICT (document_id) DO UPDATE
            SET identity = EXCLUDED.identity, status = 'building', error_message = NULL,
                updated_at = now()
            """,
            (document_id, collection_id, identity),
        )


def save_tree(
    conn: psycopg.Connection, document_id: str, levels: list[list[TreeNode]], chunk_count: int
) -> None:
    """Replace the document's nodes and mark the tree ready, in one transaction."""
    nodes = [node for level in levels for node in level]
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM summary_tree_nodes WHERE document_id = %s", (document_id,))
        cur.executemany(
            """
            INSERT INTO summary_tree_nodes
                (document_id, level, position, first_chunk, last_chunk, text)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            [(document_id, n.level, n.position, n.first_chunk, n.last_chunk, n.text)
             for n in nodes],
        )
        cur.execute(
            """
            UPDATE summary_trees
            SET status = 'ready', levels = %s, node_count = %s, chunk_count = %s,
                updated_at = now()
            WHERE document_id = %s
            """,
            (len(levels), len(nodes), chunk_count, document_id),
        )


def mark_failed(conn: psycopg.Connection, document_id: str, message: str) -> None:
    """Record that the build failed; the summary route then uses the capped fallback."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE summary_trees SET status = 'failed', error_message = %s, updated_at = now()
            WHERE document_id = %s
            """,
            (message[:500], document_id),
        )


def context_nodes(conn: psycopg.Connection, document_id: str, max_nodes: int) -> list[str]:
    """Return the node texts of the most detailed level with at most max_nodes nodes, in order.

    [] when the document has no ready tree.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT n.level, count(*) FROM summary_tree_nodes n
            JOIN summary_trees t ON t.document_id = n.document_id AND t.status = 'ready'
            WHERE n.document_id = %s GROUP BY n.level
            """,
            (document_id,),
        )
        level = choose_level(dict(cur.fetchall()), max_nodes)
        if level is None:
            return []
        cur.execute(
            "SELECT text FROM summary_tree_nodes WHERE document_id = %s AND level = %s "
            "ORDER BY position",
            (document_id, level),
        )
        return [row[0] for row in cur.fetchall()]


def ready_document_ids(conn: psycopg.Connection, collection_id: str) -> list[str]:
    """Return the IDs of a collection's ready documents (for the backfill)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id::text FROM documents WHERE collection_id = %s AND status = 'ready' "
            "ORDER BY filename",
            (collection_id,),
        )
        return [row[0] for row in cur.fetchall()]
