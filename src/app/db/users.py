"""User lookups. Users are created on first verified sign-in, keyed by email."""

from uuid import UUID

from app.db.database import AsyncDb


async def upsert_user(db: AsyncDb, email: str, display_name: str) -> UUID:
    """Create the user for this email, or refresh the display name, and return the user ID."""
    user_id = await db.query_value(
        """
        INSERT INTO users (id, email, display_name)
        VALUES (gen_random_uuid(), %s, %s)
        ON CONFLICT (email) DO UPDATE SET display_name = EXCLUDED.display_name
        RETURNING id
        """,
        (email, display_name),
    )
    return UUID(str(user_id))
