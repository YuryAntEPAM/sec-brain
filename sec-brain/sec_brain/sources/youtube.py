"""YouTube source connector: extract transcript from a YouTube video."""

import re

import structlog

from sec_brain.exceptions import YouTubeError
from sec_brain.sources.base import BaseSource, RawContent, SourceType

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})")


def _seconds_to_hms(seconds: float) -> str:
    """Convert a float number of seconds to HH:MM:SS string."""
    total = int(seconds)
    h, remainder = divmod(total, 3600)
    m, s = divmod(remainder, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_transcript(snippets: list[object]) -> str:
    """Format transcript snippets as timestamped lines.

    Each line is formatted as ``[HH:MM:SS] text`` so the AI can read
    real timing information and emit accurate timestamps.

    Args:
        snippets: List of ``FetchedTranscriptSnippet`` objects with
            ``.start`` (float seconds) and ``.text`` (str) attributes.

    Returns:
        A multi-line string with one timestamped entry per snippet.
    """
    lines: list[str] = []
    for snippet in snippets:
        ts = _seconds_to_hms(snippet.start)  # type: ignore[union-attr]
        lines.append(f"[{ts}] {snippet.text}")  # type: ignore[union-attr]
    return "\n".join(lines)


def _extract_video_id(url: str) -> str:
    """Parse a YouTube video ID from a URL.

    Args:
        url: A YouTube watch URL or short youtu.be URL.

    Returns:
        The 11-character video ID string.

    Raises:
        YouTubeError: If the video ID cannot be parsed from the URL.
    """
    match = _VIDEO_ID_RE.search(url)
    if not match:
        raise YouTubeError(f"Could not parse YouTube video ID from: {url}")
    return match.group(1)


class YouTubeSource(BaseSource):
    """Fetches the transcript of a YouTube video.

    Uses youtube-transcript-api to retrieve auto-generated or manual captions.
    Transcript entries are concatenated into a single plain-text body.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.YOUTUBE

    async def fetch(  # type: ignore[override]
        self, url: str = "", **kwargs: object
    ) -> list[RawContent]:
        """Fetch the transcript for a YouTube video.

        Args:
            url: A YouTube video URL (watch or short form).

        Returns:
            A single-item list containing the transcript as RawContent.

        Raises:
            YouTubeError: If the transcript cannot be retrieved or is disabled.
        """
        if not url:
            raise YouTubeError("url must be provided")

        try:
            from youtube_transcript_api import (  # type: ignore[import-untyped]
                YouTubeTranscriptApi,
            )
            from youtube_transcript_api._errors import (  # type: ignore[import-untyped]
                NoTranscriptFound,
                TranscriptsDisabled,
            )
        except ImportError as exc:
            raise YouTubeError(
                "youtube-transcript-api is not installed. "
                "Run: pip install youtube-transcript-api"
            ) from exc

        video_id = _extract_video_id(url)
        log = logger.bind(video_id=video_id, url=url)
        log.info("youtube_fetch_start")

        try:
            # v1.x API: instantiate the class, then call .fetch()
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id)
        except TranscriptsDisabled as exc:
            raise YouTubeError(
                f"Transcripts are disabled for video: {video_id}"
            ) from exc
        except NoTranscriptFound as exc:
            raise YouTubeError(
                f"No transcript found for video: {video_id}"
            ) from exc
        except Exception as exc:
            raise YouTubeError(
                f"Failed to get transcript for video {video_id}: {exc}"
            ) from exc

        snippets = list(fetched)
        transcript_text = _format_transcript(snippets)
        video_title = f"YouTube video {video_id}"
        duration_s = snippets[-1].start + snippets[-1].duration if snippets else 0

        log.info(
            "youtube_fetch_done",
            transcript_length=len(transcript_text),
            duration_seconds=int(duration_s),
        )
        return [
            RawContent(
                source_type=self.source_type,
                title=video_title,
                body=transcript_text,
                original_url=url,
                metadata={
                    "video_id": video_id,
                    "duration_seconds": str(int(duration_s)),
                },
            )
        ]
