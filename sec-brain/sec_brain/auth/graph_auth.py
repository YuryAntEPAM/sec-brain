"""Microsoft Graph API authentication using delegated (user) permissions.

Uses the Device Code Flow — the user visits a URL, enters a short code,
logs in with their Microsoft account, and the app receives a token.
The token is cached locally so the user only needs to log in once.
"""

import json
from pathlib import Path

import httpx
import structlog

from sec_brain.config import settings
from sec_brain.exceptions import GraphAPIError

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# Microsoft identity platform endpoints
_AUTHORITY = "https://login.microsoftonline.com/{tenant_id}"
_DEVICE_CODE_URL = _AUTHORITY + "/oauth2/v2.0/devicecode"
_TOKEN_URL = _AUTHORITY + "/oauth2/v2.0/token"

# Scopes required for Outlook + Teams
GRAPH_SCOPES = [
    "Mail.Read",
    "Chat.Read",
    "OnlineMeetings.Read",
    "Calendars.Read",
    "offline_access",  # enables refresh tokens
]

# Where to cache the token on disk
_TOKEN_CACHE_PATH = Path.home() / ".sec-brain" / "token_cache.json"


def _load_cached_token() -> dict[str, str] | None:
    """Load a previously saved token from disk."""
    if _TOKEN_CACHE_PATH.exists():
        try:
            return json.loads(_TOKEN_CACHE_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _save_token(token_data: dict[str, str]) -> None:
    """Persist a token to disk for reuse across sessions."""
    _TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _TOKEN_CACHE_PATH.write_text(json.dumps(token_data, indent=2))


def _clear_token_cache() -> None:
    """Remove the cached token (forces re-login on next sync)."""
    if _TOKEN_CACHE_PATH.exists():
        _TOKEN_CACHE_PATH.unlink()


async def _refresh_access_token(refresh_token: str) -> dict[str, str]:
    """Use a refresh token to get a new access token silently."""
    tenant_id = settings.graph_tenant_id
    async with httpx.AsyncClient() as client:
        response = await client.post(
            _TOKEN_URL.format(tenant_id=tenant_id),
            data={
                "client_id": settings.graph_client_id,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "scope": " ".join(GRAPH_SCOPES),
            },
        )
    if response.status_code != 200:
        body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        if 7000218 in body.get("error_codes", []):
            raise GraphAPIError(
                "Azure AD app is registered as a confidential client but Device Code Flow "
                "requires a public client.\n\n"
                "Fix: In Azure Portal → App registrations → your app → Authentication\n"
                "  → Advanced settings → set 'Allow public client flows' to Yes → Save."
            )
        raise GraphAPIError(f"Token refresh failed: {response.text}")
    return response.json()


async def get_access_token() -> str:
    """Return a valid access token, refreshing or re-authenticating as needed.

    Flow:
    1. Try cached token — if fresh, return it.
    2. Try refresh token — if valid, exchange for new access token.
    3. Fall back to Device Code Flow — prints a URL+code for the user to visit.

    Returns:
        A valid Bearer access token string.

    Raises:
        GraphAPIError: If authentication fails at any step.
    """
    cached = _load_cached_token()

    # Try to refresh silently first
    if cached and cached.get("refresh_token"):
        try:
            logger.info("graph_auth_refreshing_token")
            new_token = await _refresh_access_token(cached["refresh_token"])
            _save_token(new_token)
            logger.info("graph_auth_token_refreshed")
            return new_token["access_token"]
        except GraphAPIError:
            logger.warning("graph_auth_refresh_failed_falling_back_to_device_code")

    # Device Code Flow — interactive login
    tenant_id = settings.graph_tenant_id
    client_id = settings.graph_client_id

    if not tenant_id or not client_id:
        raise GraphAPIError(
            "GRAPH_TENANT_ID and GRAPH_CLIENT_ID must be set in .env to use Outlook/Teams sync."
        )

    async with httpx.AsyncClient() as client:
        # Step 1: request a device code
        dc_response = await client.post(
            _DEVICE_CODE_URL.format(tenant_id=tenant_id),
            data={
                "client_id": client_id,
                "scope": " ".join(GRAPH_SCOPES),
            },
        )
    if dc_response.status_code != 200:
        raise GraphAPIError(f"Device code request failed: {dc_response.text}")

    dc_data = dc_response.json()
    print(
        f"\n{'='*60}\n"
        f"To connect your Microsoft account, visit:\n\n"
        f"  {dc_data['verification_uri']}\n\n"
        f"And enter the code:  {dc_data['user_code']}\n"
        f"{'='*60}\n"
    )

    # Step 2: poll until the user completes login
    import asyncio
    interval = int(dc_data.get("interval", 5))
    expires_in = int(dc_data.get("expires_in", 900))
    elapsed = 0

    async with httpx.AsyncClient() as client:
        while elapsed < expires_in:
            await asyncio.sleep(interval)
            elapsed += interval

            poll_response = await client.post(
                _TOKEN_URL.format(tenant_id=tenant_id),
                data={
                    "client_id": client_id,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": dc_data["device_code"],
                },
            )
            poll_data = poll_response.json()

            if "access_token" in poll_data:
                _save_token(poll_data)
                logger.info("graph_auth_login_successful")
                print("Login successful!\n")
                return poll_data["access_token"]

            error = poll_data.get("error", "")
            if error == "authorization_pending":
                continue  # still waiting for user
            elif error == "slow_down":
                interval += 5
                continue
            elif error == "invalid_client" and 7000218 in poll_data.get("error_codes", []):
                raise GraphAPIError(
                    "Azure AD app is registered as a confidential client but Device Code Flow "
                    "requires a public client.\n\n"
                    "Fix: In Azure Portal → App registrations → your app → Authentication\n"
                    "  → Advanced settings → set 'Allow public client flows' to Yes → Save."
                )
            else:
                raise GraphAPIError(f"Device code polling failed: {poll_data}")

    raise GraphAPIError("Device code flow timed out — please try again.")
