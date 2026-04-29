"""Abstract base class for all data source connectors."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class SourceType(StrEnum):
    """Identifies which source produced a piece of raw content."""

    OUTLOOK = "outlook"
    TEAMS = "teams"
    WEB = "web"
    YOUTUBE = "youtube"
    DOCUMENT = "document"


@dataclass
class RawContent:
    """Raw, unprocessed content fetched from a source, before AI summarisation."""

    source_type: SourceType
    title: str
    body: str
    captured_at: datetime = field(default_factory=datetime.utcnow)
    original_url: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


class BaseSource(ABC):
    """Contract that every data source connector must implement."""

    @property
    @abstractmethod
    def source_type(self) -> SourceType:
        """Return the SourceType enum value for this connector."""

    @abstractmethod
    async def fetch(self, **kwargs: object) -> list[RawContent]:
        """Fetch raw content items from this source.

        Returns:
            A list of RawContent objects ready for AI processing.
        """
