"""Core AI logic: parse LLM output into structured NoteContent objects."""

import json
import re

import structlog

from sec_brain.ai.client import AzureAIClient
from sec_brain.ai.prompts import (
    DOCUMENT_CHUNK_SYSTEM_PROMPT,
    DOCUMENT_CHUNK_USER_TEMPLATE,
    DOCUMENT_MERGE_SYSTEM_PROMPT,
    DOCUMENT_MERGE_USER_TEMPLATE,
    DOCUMENT_SYSTEM_PROMPT,
    DOCUMENT_USER_TEMPLATE,
    EMAIL_SYSTEM_PROMPT,
    EMAIL_USER_TEMPLATE,
    TEAMS_SYSTEM_PROMPT,
    TEAMS_USER_TEMPLATE,
    WEB_SYSTEM_PROMPT,
    WEB_USER_TEMPLATE,
    YOUTUBE_CHUNK_SYSTEM_PROMPT,
    YOUTUBE_CHUNK_USER_TEMPLATE,
    YOUTUBE_MERGE_SYSTEM_PROMPT,
    YOUTUBE_MERGE_USER_TEMPLATE,
    YOUTUBE_SYSTEM_PROMPT,
    YOUTUBE_USER_TEMPLATE,
)
from sec_brain.exceptions import SummarisationError

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class NoteContent:
    """Structured content extracted by the AI, ready to be rendered as a note."""

    def __init__(
        self,
        title: str,
        summary: str,
        key_points: list[str],
        tags: list[str],
        action_items: list[str],
        extra: dict[str, object] | None = None,
    ) -> None:
        self.title = title
        self.summary = summary
        self.key_points = key_points
        self.tags = tags
        self.action_items = action_items
        self.extra = extra or {}

    def __repr__(self) -> str:
        return f"NoteContent(title={self.title!r}, tags={self.tags})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_json_response(raw: str) -> dict[str, object]:
    """Extract and parse the JSON block from the LLM response.

    The model is instructed to return pure JSON but sometimes wraps it
    in markdown fences — strip those before parsing.
    """
    # Remove optional ```json ... ``` fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SummarisationError(
            f"LLM returned non-JSON output: {raw[:200]!r}"
        ) from exc
    if not isinstance(data, dict):
        raise SummarisationError(f"Expected JSON object, got {type(data).__name__}")
    return data  # type: ignore[return-value]


def _build_note_content(data: dict[str, object], **extra: object) -> NoteContent:
    known_keys = {"title", "summary", "key_points", "tags", "action_items"}
    remainder = {k: v for k, v in data.items() if k not in known_keys}

    raw_points = data.get("key_points")
    raw_tags = data.get("tags")
    raw_actions = data.get("action_items")

    return NoteContent(
        title=str(data.get("title", "Untitled")),
        summary=str(data.get("summary", "")),
        key_points=[str(p) for p in (raw_points if isinstance(raw_points, list) else [])],
        tags=[str(t) for t in (raw_tags if isinstance(raw_tags, list) else [])],
        action_items=[str(a) for a in (raw_actions if isinstance(raw_actions, list) else [])],
        extra={**remainder, **extra},
    )


# ---------------------------------------------------------------------------
# Transcript chunking helpers
# ---------------------------------------------------------------------------

_CHUNK_SIZE = 12_000   # chars per chunk sent to the model
_SHORT_TRANSCRIPT = 14_000  # below this, use single-call path
_SHORT_DOCUMENT = 14_000   # below this, use single-call path for documents


def _split_transcript(transcript: str, chunk_size: int = _CHUNK_SIZE) -> list[str]:
    """Split a timestamped transcript into chunks of at most ``chunk_size`` chars.

    Splits on newlines to avoid cutting mid-line.  Each chunk is at most
    ``chunk_size`` characters long.
    """
    lines = transcript.splitlines(keepends=True)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        if current_len + len(line) > chunk_size and current:
            chunks.append("".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line)

    if current:
        chunks.append("".join(current))

    return chunks


def _split_document(content: str, chunk_size: int = _CHUNK_SIZE) -> list[str]:
    """Split document text into chunks of at most ``chunk_size`` chars.

    Prefers splitting on paragraph boundaries (double newlines) so that
    sentences and paragraphs are not cut in the middle.  Falls back to
    splitting on single newlines when a paragraph itself exceeds
    ``chunk_size``.
    """
    # Split on paragraph breaks first, then fall back to line breaks.
    paragraphs = content.split("\n\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        segment = para + "\n\n"
        # If a single paragraph exceeds chunk_size, split it on newlines.
        if len(segment) > chunk_size:
            lines = segment.splitlines(keepends=True)
            for line in lines:
                if current_len + len(line) > chunk_size and current:
                    chunks.append("".join(current))
                    current = []
                    current_len = 0
                current.append(line)
                current_len += len(line)
        else:
            if current_len + len(segment) > chunk_size and current:
                chunks.append("".join(current))
                current = []
                current_len = 0
            current.append(segment)
            current_len += len(segment)

    if current:
        chunks.append("".join(current))

    return chunks


# ---------------------------------------------------------------------------
# Public summariser functions
# ---------------------------------------------------------------------------


class Summariser:
    """Wraps AzureAIClient and exposes one method per source type."""

    def __init__(self, client: AzureAIClient | None = None) -> None:
        self._client = client or AzureAIClient()

    async def summarise_web(self, url: str, content: str) -> NoteContent:
        """Summarise a web page."""
        log = logger.bind(url=url)
        log.info("summarise_web_start")
        user_prompt = WEB_USER_TEMPLATE.format(url=url, content=content[:12_000])
        raw = await self._client.complete(WEB_SYSTEM_PROMPT, user_prompt)
        data = _parse_json_response(raw)
        log.info("summarise_web_done")
        return _build_note_content(data)

    async def summarise_email(
        self,
        sender: str,
        subject: str,
        date: str,
        body: str,
    ) -> NoteContent:
        """Summarise an email."""
        log = logger.bind(subject=subject)
        log.info("summarise_email_start")
        user_prompt = EMAIL_USER_TEMPLATE.format(
            sender=sender,
            subject=subject,
            date=date,
            body=body[:10_000],
        )
        raw = await self._client.complete(EMAIL_SYSTEM_PROMPT, user_prompt)
        data = _parse_json_response(raw)
        log.info("summarise_email_done")
        return _build_note_content(data)

    async def summarise_teams(
        self,
        title: str,
        date: str,
        content: str,
        content_type: str = "chat",
    ) -> NoteContent:
        """Summarise a Teams chat or meeting transcript."""
        label = "Meeting transcript" if content_type == "meeting" else "Chat conversation"
        log = logger.bind(teams_title=title, content_type=content_type)
        log.info("summarise_teams_start")
        user_prompt = TEAMS_USER_TEMPLATE.format(
            content_type=content_type,
            content_type_label=label,
            title=title,
            date=date,
            content=content[:12_000],
        )
        raw = await self._client.complete(TEAMS_SYSTEM_PROMPT, user_prompt)
        data = _parse_json_response(raw)
        log.info("summarise_teams_done")
        return _build_note_content(data)

    async def summarise_youtube(
        self,
        url: str,
        video_title: str,
        transcript: str,
    ) -> NoteContent:
        """Summarise a YouTube video transcript.

        For short transcripts (under ~14k chars) a single LLM call is used.
        For longer transcripts the text is split into ~12k-char chunks,
        each chunk is summarised independently, and the results are merged
        in a final LLM call so that the whole video is represented.
        """
        log = logger.bind(url=url, transcript_length=len(transcript))
        log.info("summarise_youtube_start")

        if len(transcript) <= _SHORT_TRANSCRIPT:
            user_prompt = YOUTUBE_USER_TEMPLATE.format(
                url=url,
                video_title=video_title,
                transcript=transcript,
            )
            raw = await self._client.complete(
                YOUTUBE_SYSTEM_PROMPT, user_prompt, max_tokens=800
            )
            data = _parse_json_response(raw)
            log.info("summarise_youtube_done", chunks=1)
            return _build_note_content(data)

        # --- chunked path for long videos ---
        chunks = _split_transcript(transcript)
        total = len(chunks)
        log.info("summarise_youtube_chunking", total_chunks=total)

        chunk_jsons: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            user_prompt = YOUTUBE_CHUNK_USER_TEMPLATE.format(
                chunk_num=i,
                total_chunks=total,
                url=url,
                video_title=video_title,
                transcript=chunk,
            )
            raw = await self._client.complete(
                YOUTUBE_CHUNK_SYSTEM_PROMPT, user_prompt, max_tokens=600
            )
            chunk_jsons.append(f"--- Chunk {i}/{total} ---\n{raw.strip()}")
            log.debug("summarise_youtube_chunk_done", chunk=i, total=total)

        merge_prompt = YOUTUBE_MERGE_USER_TEMPLATE.format(
            total_chunks=total,
            url=url,
            video_title=video_title,
            chunk_summaries="\n\n".join(chunk_jsons),
        )
        raw_merged = await self._client.complete(
            YOUTUBE_MERGE_SYSTEM_PROMPT, merge_prompt, max_tokens=3000
        )
        data = _parse_json_response(raw_merged)
        log.info("summarise_youtube_done", chunks=total)
        return _build_note_content(data)

    async def summarise_document(
        self,
        filename: str,
        content: str,
    ) -> NoteContent:
        """Summarise a PDF or Word document.

        For short documents (under ~14k chars) a single LLM call is used.
        For longer documents the text is split into ~12k-char chunks on
        paragraph boundaries, each chunk is summarised independently, and
        the results are merged in a final LLM call so the whole document
        is represented without truncation.
        """
        log = logger.bind(filename=filename, content_length=len(content))
        log.info("summarise_document_start")

        if len(content) <= _SHORT_DOCUMENT:
            user_prompt = DOCUMENT_USER_TEMPLATE.format(
                filename=filename,
                content=content,
            )
            raw = await self._client.complete(
                DOCUMENT_SYSTEM_PROMPT, user_prompt, max_tokens=700
            )
            data = _parse_json_response(raw)
            log.info("summarise_document_done", chunks=1)
            return _build_note_content(data)

        # --- chunked path for long documents ---
        chunks = _split_document(content)
        total = len(chunks)
        log.info("summarise_document_chunking", total_chunks=total)

        chunk_jsons: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            user_prompt = DOCUMENT_CHUNK_USER_TEMPLATE.format(
                chunk_num=i,
                total_chunks=total,
                filename=filename,
                content=chunk,
            )
            raw = await self._client.complete(
                DOCUMENT_CHUNK_SYSTEM_PROMPT, user_prompt, max_tokens=600
            )
            chunk_jsons.append(f"--- Section {i}/{total} ---\n{raw.strip()}")
            log.debug("summarise_document_chunk_done", chunk=i, total=total)

        merge_prompt = DOCUMENT_MERGE_USER_TEMPLATE.format(
            total_chunks=total,
            filename=filename,
            chunk_summaries="\n\n".join(chunk_jsons),
        )
        raw_merged = await self._client.complete(
            DOCUMENT_MERGE_SYSTEM_PROMPT, merge_prompt, max_tokens=1500
        )
        data = _parse_json_response(raw_merged)
        log.info("summarise_document_done", chunks=total)
        return _build_note_content(data)
