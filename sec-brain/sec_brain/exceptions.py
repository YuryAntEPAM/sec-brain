"""Custom exception hierarchy for sec-brain."""


class SecBrainError(Exception):
    """Base exception for all sec-brain errors."""


# ------------------------------------------------------------------
# Source / ingestion errors
# ------------------------------------------------------------------


class SourceError(SecBrainError):
    """Raised when a data source fails to fetch content."""


class GraphAPIError(SourceError):
    """Raised when a Microsoft Graph API request fails."""


class WebFetchError(SourceError):
    """Raised when a web page cannot be fetched or parsed."""


class YouTubeError(SourceError):
    """Raised when a YouTube transcript cannot be retrieved."""


class DocumentParseError(SourceError):
    """Raised when a PDF or Word document cannot be parsed."""


# ------------------------------------------------------------------
# AI / summarisation errors
# ------------------------------------------------------------------


class SummarisationError(SecBrainError):
    """Raised when Azure OpenAI fails to produce a valid response."""


class PromptTooLongError(SummarisationError):
    """Raised when input text exceeds the model's context window."""


# ------------------------------------------------------------------
# Vault / storage errors
# ------------------------------------------------------------------


class VaultError(SecBrainError):
    """Raised when writing to the Obsidian vault fails."""


class NoteAlreadyExistsError(VaultError):
    """Raised when a note with the same slug already exists and overwrite is disabled."""
