"""Authentication seam and authorization checks for collections and workspaces.

current_user_id resolves the caller. A request with a Google ID token in its Authorization
header is verified and mapped to a user row. A request without a token acts as the dev fixture
user, but only when ALLOW_DEV_USER is on and the app is not in cloud mode.

Every route that touches a collection calls authorize_collection. Unknown and unauthorized
collections both return 404, so the API does not reveal which collection IDs exist elsewhere.
"""

from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request

from app.api.google_identity import verify_google_token
from app.config.settings import Settings, get_settings
from app.db.collections import collection_membership, workspace_role
from app.db.connection import get_db
from app.db.database import AsyncDb
from app.db.users import upsert_user
from app.observability import bind_log_context
from app.rag.prompts.patterns import BEARER_PREFIX, WRITE_ROLES


def bearer_token(authorization: str | None) -> str | None:
    """Return the token from an 'Authorization: Bearer <token>' header, or None when absent."""
    if not authorization or not authorization.startswith(BEARER_PREFIX):
        return None
    token = authorization[len(BEARER_PREFIX) :].strip()
    return token or None


async def current_user_id(
    request: Request, authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings), db: AsyncDb = Depends(get_db),
) -> UUID:
    """Return the signed-in user's ID from a verified Google token, or the dev user locally.

    The ID (never the email or name) is bound to the request's log lines and kept on
    request.state for the request-completed line.
    """
    token = bearer_token(authorization)
    if token is None:
        if settings.allow_dev_user and not settings.is_cloud:
            return _logged(request, settings.dev_user_id)
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    claims = await verify_google_token(token, settings)
    return _logged(request, await upsert_user(db, claims["email"], claims["name"]))


def _logged(request: Request, user_id: UUID) -> UUID:
    """Bind the user ID to the log context and the request, then return it."""
    bind_log_context(user_id=str(user_id))
    request.state.user_id = str(user_id)
    return user_id


async def authorize_collection(
    db: AsyncDb, collection_id: UUID, user_id: UUID, write: bool = False
) -> str:
    """Return the collection's workspace ID when the user may access it.

    Raise 404 when the collection is missing or the user is not in its workspace. Raise 403
    when the action needs a write role and the user is a reader.
    """
    membership = await collection_membership(db, collection_id, user_id)
    if membership is None:
        raise HTTPException(status_code=404, detail="Unknown collection.")
    workspace_id, role = membership
    if write and role not in WRITE_ROLES:
        raise HTTPException(status_code=403, detail="Read-only access to this collection.")
    return workspace_id


async def authorize_workspace_read(db: AsyncDb, workspace_id: UUID, user_id: UUID) -> None:
    """Raise 404 when the user is not a member of the workspace. Any role may read."""
    if await workspace_role(db, workspace_id, user_id) is None:
        raise HTTPException(status_code=404, detail="Unknown workspace.")


async def authorize_workspace_write(db: AsyncDb, workspace_id: UUID, user_id: UUID) -> None:
    """Raise 404 when the user is not in the workspace, and 403 when they cannot write to it."""
    role = await workspace_role(db, workspace_id, user_id)
    if role is None:
        raise HTTPException(status_code=404, detail="Unknown workspace.")
    if role not in WRITE_ROLES:
        raise HTTPException(status_code=403, detail="Read-only access to this workspace.")
