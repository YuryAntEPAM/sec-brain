"""Teams source connector — fetches unread chats and meeting transcripts via Graph API."""

from datetime import datetime, timedelta, timezone

import httpx
import structlog

from sec_brain.auth.graph_auth import get_access_token
from sec_brain.exceptions import GraphAPIError
from sec_brain.sources.base import BaseSource, RawContent, SourceType

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_GRAPH_BASE = "https://graph.microsoft.com/v1.0"
_GRAPH_BETA = "https://graph.microsoft.com/beta"  # transcripts only available in beta


class TeamsSource(BaseSource):
    """Fetches unread Teams chats and meeting transcripts via Microsoft Graph API.

    Uses delegated auth (Device Code Flow).
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.TEAMS

    async def fetch(  # type: ignore[override]
        self,
        hours_back: int = 24,
        **kwargs: object,
    ) -> list[RawContent]:
        """Fetch unread chats and recent meeting transcripts.

        Args:
            hours_back: How far back to look for messages/meetings.

        Returns:
            List of RawContent items (one per chat thread + one per transcript).

        Raises:
            GraphAPIError: If any Graph API request fails.
        """
        token = await get_access_token()
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        since = datetime.now(tz=timezone.utc) - timedelta(hours=hours_back)

        results: list[RawContent] = []

        chats = await self._fetch_unread_chats(headers, since)
        results.extend(chats)

        transcripts = await self._fetch_meeting_transcripts(headers, since)
        results.extend(transcripts)

        logger.info("teams_fetch_done", total=len(results))
        return results

    # ------------------------------------------------------------------
    # Chats
    # ------------------------------------------------------------------

    async def _fetch_unread_chats(
        self,
        headers: dict[str, str],
        since: datetime,
    ) -> list[RawContent]:
        """Fetch unread messages from all chat threads."""
        log = logger.bind(source="teams_chats")
        log.info("teams_chats_fetch_start")

        async with httpx.AsyncClient(timeout=30) as client:
            chats_resp = await client.get(
                f"{_GRAPH_BASE}/me/chats",
                headers=headers,
                params={"$select": "id,topic,chatType,lastUpdatedDateTime"},
            )

        if chats_resp.status_code != 200:
            raise GraphAPIError(
                f"Failed to fetch chats ({chats_resp.status_code}): {chats_resp.text}"
            )

        chats = chats_resp.json().get("value", [])
        results: list[RawContent] = []

        for chat in chats:
            chat_id = chat["id"]
            topic = chat.get("topic") or f"Chat {chat_id[:8]}"
            chat_type = chat.get("chatType", "oneOnOne")

            # Only fetch chats updated since our cutoff
            last_updated_str = chat.get("lastUpdatedDateTime", "")
            if last_updated_str:
                last_updated = datetime.fromisoformat(last_updated_str.replace("Z", "+00:00"))
                if last_updated < since:
                    continue

            messages = await self._fetch_chat_messages(headers, chat_id, since)
            if not messages:
                continue

            body = self._format_chat_messages(messages)
            if not body.strip():
                logger.debug(
                    "teams_chat_skipped_empty_body",
                    chat_id=chat_id,
                    topic=topic,
                    message_count=len(messages),
                )
                continue

            results.append(
                RawContent(
                    source_type=self.source_type,
                    title=topic,
                    body=body,
                    metadata={
                        "content_type": "chat",
                        "chat_type": chat_type,
                        "date": since.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                )
            )

        log.info("teams_chats_fetch_done", count=len(results))
        return results

    async def _fetch_chat_messages(
        self,
        headers: dict[str, str],
        chat_id: str,
        since: datetime,
    ) -> list[dict[str, object]]:
        """Fetch messages from a single chat thread since a given time.

        Graph API notes for /me/chats/{id}/messages:
        - $select is not supported.
        - $filter on createdDateTime only supports 'lt', not 'gt'/'ge'.
        - $filter on lastModifiedDateTime supports 'gt' and 'lt', but only
          when paired with $orderby on the same property.
        We therefore fetch the 50 most recent messages sorted by createdDateTime
        desc and filter client-side to keep only messages newer than `since`.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{_GRAPH_BASE}/me/chats/{chat_id}/messages",
                headers=headers,
                params={
                    "$top": "50",
                    "$orderby": "createdDateTime desc",
                },
            )
        if resp.status_code != 200:
            logger.warning(
                "teams_chat_messages_fetch_failed",
                chat_id=chat_id,
                status=resp.status_code,
                detail=resp.text[:200],
            )
            return []

        messages = resp.json().get("value", [])
        filtered: list[dict[str, object]] = []
        for m in messages:
            created_str = m.get("createdDateTime", "")
            if created_str:
                created = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
                if created < since:
                    break  # sorted desc — all remaining are older
            if m.get("body", {}).get("content"):
                filtered.append(m)
        return filtered

    @staticmethod
    def _format_chat_messages(messages: list[dict[str, object]]) -> str:
        """Convert raw message dicts into a readable transcript string."""
        import re
        lines: list[str] = []
        for msg in reversed(messages):  # oldest first
            sender_info = msg.get("from") or {}
            user_info = sender_info.get("user") if isinstance(sender_info, dict) else {}
            name = (user_info.get("displayName") if isinstance(user_info, dict) else None) or "Unknown"
            body_info = msg.get("body") or {}
            content = (body_info.get("content") if isinstance(body_info, dict) else "") or ""
            # strip HTML tags
            content = re.sub(r"<[^>]+>", " ", content).strip()
            if content:
                lines.append(f"{name}: {content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Meeting transcripts
    # ------------------------------------------------------------------

    async def _fetch_meeting_transcripts(
        self,
        headers: dict[str, str],
        since: datetime,
    ) -> list[RawContent]:
        """Fetch transcripts from recent online meetings.

        Strategy:
        1. Use /me/calendarView to list meeting events in the time window
           (this endpoint supports date range queries).
        2. For each event that has an onlineMeeting joinUrl, look up the
           onlineMeeting object via $filter=JoinWebUrl eq '...'.
        3. Fetch transcripts for each meeting via the beta endpoint.
        """
        log = logger.bind(source="teams_transcripts")
        log.info("teams_transcripts_fetch_start")

        now = datetime.now(tz=timezone.utc)
        since_str = since.strftime("%Y-%m-%dT%H:%M:%SZ")
        now_str = now.strftime("%Y-%m-%dT%H:%M:%SZ")

        async with httpx.AsyncClient(timeout=30) as client:
            calendar_resp = await client.get(
                f"{_GRAPH_BASE}/me/calendarView",
                headers=headers,
                params={
                    "startDateTime": since_str,
                    "endDateTime": now_str,
                    "$select": "subject,start,onlineMeeting",
                    "$top": "20",
                },
            )

        if calendar_resp.status_code != 200:
            logger.warning(
                "teams_calendar_fetch_failed",
                status=calendar_resp.status_code,
                detail=calendar_resp.text[:200],
            )
            return []

        events = calendar_resp.json().get("value", [])
        results: list[RawContent] = []

        for event in events:
            online_meeting_info = event.get("onlineMeeting")
            if not isinstance(online_meeting_info, dict):
                continue
            join_url = online_meeting_info.get("joinUrl")
            if not join_url:
                continue

            subject = event.get("subject") or "Untitled Meeting"
            start = event.get("start", {}).get("dateTime", "")

            # Look up the onlineMeeting object to get its Graph meeting ID
            async with httpx.AsyncClient(timeout=30) as client:
                meeting_resp = await client.get(
                    f"{_GRAPH_BASE}/me/onlineMeetings",
                    headers=headers,
                    params={"$filter": f"JoinWebUrl eq '{join_url}'"},
                )

            if meeting_resp.status_code != 200:
                logger.warning(
                    "teams_meeting_lookup_failed",
                    status=meeting_resp.status_code,
                    subject=subject,
                )
                continue

            meetings = meeting_resp.json().get("value", [])
            if not meetings:
                continue
            meeting_id = meetings[0]["id"]

            transcript_text = await self._fetch_transcript_for_meeting(headers, meeting_id)
            if not transcript_text:
                continue

            results.append(
                RawContent(
                    source_type=self.source_type,
                    title=subject,
                    body=transcript_text,
                    metadata={
                        "content_type": "meeting",
                        "date": start,
                    },
                )
            )

        log.info("teams_transcripts_fetch_done", count=len(results))
        return results

    async def _fetch_transcript_for_meeting(
        self,
        headers: dict[str, str],
        meeting_id: str,
    ) -> str:
        """Fetch the VTT transcript for a meeting and convert to plain text."""
        async with httpx.AsyncClient(timeout=30) as client:
            # List transcripts for this meeting (beta endpoint)
            list_resp = await client.get(
                f"{_GRAPH_BETA}/me/onlineMeetings/{meeting_id}/transcripts",
                headers=headers,
            )

        if list_resp.status_code != 200:
            return ""

        transcripts = list_resp.json().get("value", [])
        if not transcripts:
            return ""

        # Use the first available transcript
        transcript_id = transcripts[0]["id"]
        async with httpx.AsyncClient(timeout=60) as client:
            content_resp = await client.get(
                f"{_GRAPH_BETA}/me/onlineMeetings/{meeting_id}/transcripts/{transcript_id}/content",
                headers={**headers, "Accept": "text/vtt"},
            )

        if content_resp.status_code != 200:
            return ""

        return _vtt_to_text(content_resp.text)


def _vtt_to_text(vtt: str) -> str:
    """Convert WebVTT transcript format to plain readable text."""
    import re
    lines: list[str] = []
    for line in vtt.splitlines():
        line = line.strip()
        # Skip VTT header, cue timestamps, and blank lines
        if not line or line.startswith("WEBVTT") or "-->" in line or line.isdigit():
            continue
        # Strip inline tags like <v Speaker Name>
        line = re.sub(r"<[^>]+>", "", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)
