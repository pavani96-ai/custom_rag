"""Verify Google sign-in ID tokens on the server.

The browser gets an ID token from Google Identity Services and sends it as a Bearer token.
This module checks the signature, the audience (our OAuth client ID), the issuer, and the
expiry through google-auth's token decoder. The signing certificates are fetched without
blocking (httpx) and kept for GOOGLE_CERTS_CACHE_S. It returns only the claims the app needs.
"""

import time

import httpx
from fastapi import HTTPException
from google.auth import jwt

from app.config.settings import Settings
from app.rag.prompts.prompts import SIGN_IN_UNAVAILABLE

ISSUERS = ("accounts.google.com", "https://accounts.google.com")
_certs: tuple[float, dict[str, str]] | None = None


async def signing_certs(settings: Settings) -> dict[str, str]:
    """Return Google's token-signing certificates, fetched at most once per cache period."""
    global _certs
    now = time.monotonic()
    if _certs is not None and now < _certs[0]:
        return _certs[1]
    try:
        async with httpx.AsyncClient(timeout=settings.google_certs_timeout_s) as client:
            reply = await client.get(settings.google_certs_url)
            reply.raise_for_status()
            certs = reply.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=SIGN_IN_UNAVAILABLE) from exc
    _certs = (now + settings.google_certs_cache_s, certs)
    return certs


async def verify_google_token(token: str, settings: Settings) -> dict:
    """Return the verified email and display name from a Google ID token, or raise 401."""
    client_id = settings.google_oauth_client_id
    if not client_id:
        raise HTTPException(status_code=401, detail="Sign-in is not configured.")
    certs = await signing_certs(settings)
    try:
        claims = jwt.decode(token, certs=certs, audience=client_id)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid sign-in token.") from exc
    if claims.get("iss") not in ISSUERS:
        raise HTTPException(status_code=401, detail="Invalid sign-in token.")
    if not claims.get("email_verified"):
        raise HTTPException(status_code=401, detail="Email address is not verified.")
    return {"email": claims["email"], "name": claims.get("name") or claims["email"]}
