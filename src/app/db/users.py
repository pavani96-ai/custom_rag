"""User lookups. Users are created on first verified sign-in, keyed by email."""

from uuid import UUID

import psycopg


def upsert_user(conn: psycopg.Connection, email: str, display_name: str) -> UUID:
    """Create the user for this email, or refresh the display name, and return the user ID."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO users (id, email, display_name)
            VALUES (gen_random_uuid(), %s, %s)
            ON CONFLICT (email) DO UPDATE SET display_name = EXCLUDED.display_name
            RETURNING id
            """,
            (email, display_name),
        )
        row = cur.fetchone()
    return UUID(str(row[0]))
