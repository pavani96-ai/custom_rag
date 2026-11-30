"""Verify Google sign-in ID tokens on the server.

The browser gets an ID token from Google Identity Services and sends it as a Bearer token.
This module checks the signature, the audience (our OAuth client ID), the issuer, and the
expiry through google-auth. It returns only the claims the app needs.
"""

from fastapi import HTTPException
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token


def verify_google_token(token: str, client_id: str) -> dict:
    """Return the verified email and display name from a Google ID token, or raise 401."""
    if not client_id:
        raise HTTPException(status_code=401, detail="Sign-in is not configured.")
    try:
        claims = id_token.verify_oauth2_token(token, google_requests.Request(), client_id)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid sign-in token.") from exc
    if not claims.get("email_verified"):
        raise HTTPException(status_code=401, detail="Email address is not verified.")
    return {"email": claims["email"], "name": claims.get("name") or claims["email"]}
