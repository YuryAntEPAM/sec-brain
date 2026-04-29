"""Web page source connector: fetch a URL and extract its main content."""

import structlog
import trafilatura

from sec_brain.exceptions import WebFetchError
from sec_brain.sources.base import BaseSource, RawContent, SourceType

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class WebSource(BaseSource):
    """Fetches a web page and extracts its main readable content.

    Uses trafilatura for content extraction (strips nav, ads, etc.) and
    falls back to the raw HTML body if trafilatura returns nothing.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.WEB

    async def fetch(self, url: str = "", **kwargs: object) -> list[RawContent]:  # type: ignore[override]
        """Fetch and extract the main content of a web page.

        Args:
            url: The full URL to fetch.

        Returns:
            A single-item list containing the extracted RawContent.

        Raises:
            WebFetchError: If the page cannot be fetched or no content is extracted.
        """
        if not url:
            raise WebFetchError("url must be provided")

        log = logger.bind(url=url)
        log.info("web_fetch_start")

        # trafilatura can fetch + extract in one call
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            raise WebFetchError(f"Failed to download page: {url}")

        content = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        if not content:
            raise WebFetchError(f"No extractable text content found at: {url}")

        # Try to get the page title from metadata
        metadata = trafilatura.extract_metadata(downloaded)
        title = metadata.title if metadata and metadata.title else url

        log.info("web_fetch_done", content_length=len(content))
        return [
            RawContent(
                source_type=self.source_type,
                title=title,
                body=content,
                original_url=url,
            )
        ]
