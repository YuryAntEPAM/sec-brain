"""Outlook email source connector — fetches emails via Microsoft Graph API."""

from datetime import datetime, timedelta, timezone

import httpx
import structlog

from sec_brain.auth.graph_auth import get_access_token
from sec_brain.exceptions import GraphAPIError
from sec_brain.sources.base import BaseSource, RawContent, SourceType

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_GRAPH_BASE = "https://graph.microsoft.com/v1.0"


class OutlookSource(BaseSource):
    """Fetches recent emails from the user's Outlook mailbox via Graph API.

    Uses delegated auth (Device Code Flow) — the user must log in once
    via browser. The token is cached in ~/.sec-brain/token_cache.json.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.OUTLOOK

    async def fetch(  # type: ignore[override]
        self,
        hours_back: int = 24,
        max_emails: int = 20,
        **kwargs: object,
    ) -> list[RawContent]:
        """Fetch recent emails from the inbox.

        Args:
            hours_back: How far back to look (default: last 24 hours).
            max_emails: Maximum number of emails to fetch per run.

        Returns:
            List of RawContent items, one per email.

        Raises:
            GraphAPIError: If the Graph API request fails.
        """
        token = await get_access_token()
        since = (datetime.now(tz=timezone.utc) - timedelta(hours=hours_back)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

        log = logger.bind(hours_back=hours_back, since=since)
        log.info("outlook_fetch_start")

        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        params = {
            "$filter": f"receivedDateTime ge {since}",
            "$orderby": "receivedDateTime desc",
            "$top": str(max_emails),
            "$select": "id,subject,from,receivedDateTime,bodyPreview,body,webLink",
        }

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                f"{_GRAPH_BASE}/me/mailFolders/inbox/messages",
                headers=headers,
                params=params,
            )

        if response.status_code != 200:
            raise GraphAPIError(
                f"Graph API email fetch failed ({response.status_code}): {response.text}"
            )

        messages = response.json().get("value", [])
        log.info("outlook_fetch_done", count=len(messages))

        results: list[RawContent] = []
        for msg in messages:
            subject = msg.get("subject") or "(no subject)"
            sender = msg.get("from", {}).get("emailAddress", {}).get("address", "unknown")
            sender_name = msg.get("from", {}).get("emailAddress", {}).get("name", sender)
            received = msg.get("receivedDateTime", "")
            body_html = msg.get("body", {}).get("content", "")
            body_text = _strip_html(body_html) or msg.get("bodyPreview", "")
            web_link = msg.get("webLink", "")

            results.append(
                RawContent(
                    source_type=self.source_type,
                    title=subject,
                    body=body_text,
                    original_url=web_link,
                    metadata={
                        "sender": f"{sender_name} <{sender}>",
                        "subject": subject,
                        "date": received,
                        "email_id": msg.get("id", ""),
                    },
                )
            )

        return results


def _strip_html(html: str) -> str:
    """Very lightweight HTML stripper — removes tags, decodes common entities."""
    import re
    text = re.sub(r"<[^>]+>", " ", html)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()
