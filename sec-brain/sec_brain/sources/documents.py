"""Document source connector: parse PDF and Word documents into plain text."""

from pathlib import Path

import structlog

from sec_brain.exceptions import DocumentParseError
from sec_brain.sources.base import BaseSource, RawContent, SourceType

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc"}


def _parse_pdf(path: Path) -> str:
    """Extract plain text from a PDF file using PyMuPDF.

    Args:
        path: Path to the PDF file.

    Returns:
        The extracted text content.

    Raises:
        DocumentParseError: If PyMuPDF is not installed or parsing fails.
    """
    try:
        import fitz  # type: ignore[import-untyped]  # PyMuPDF
    except ImportError as exc:
        raise DocumentParseError(
            "PyMuPDF is not installed. Run: pip install pymupdf"
        ) from exc

    try:
        doc = fitz.open(str(path))
        return "\n".join(page.get_text() for page in doc)
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse PDF '{path.name}': {exc}") from exc


def _parse_docx(path: Path) -> str:
    """Extract plain text from a Word (.docx / .doc) file using python-docx.

    Args:
        path: Path to the Word document.

    Returns:
        The extracted text content (non-empty paragraphs joined by newlines).

    Raises:
        DocumentParseError: If python-docx is not installed or parsing fails.
    """
    try:
        from docx import Document  # type: ignore[import-untyped]
    except ImportError as exc:
        raise DocumentParseError(
            "python-docx is not installed. Run: pip install python-docx"
        ) from exc

    try:
        doc_obj = Document(str(path))
        return "\n".join(p.text for p in doc_obj.paragraphs if p.text.strip())
    except Exception as exc:
        raise DocumentParseError(
            f"Failed to parse Word document '{path.name}': {exc}"
        ) from exc


class DocumentSource(BaseSource):
    """Parses a local PDF or Word document into plain text.

    Supported formats:
        - ``.pdf``  — parsed with PyMuPDF (fitz)
        - ``.docx`` / ``.doc`` — parsed with python-docx
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.DOCUMENT

    async def fetch(  # type: ignore[override]
        self, path: Path | None = None, **kwargs: object
    ) -> list[RawContent]:
        """Parse a document and return its text content.

        Args:
            path: ``pathlib.Path`` to the local document file.

        Returns:
            A single-item list containing the parsed document as RawContent.

        Raises:
            DocumentParseError: If the file type is unsupported or parsing fails.
        """
        if path is None:
            raise DocumentParseError("path must be provided")

        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(_SUPPORTED_SUFFIXES))
            raise DocumentParseError(
                f"Unsupported file type '{suffix}'. Supported: {supported}"
            )

        log = logger.bind(filename=path.name, suffix=suffix)
        log.info("document_parse_start")

        if suffix == ".pdf":
            content = _parse_pdf(path)
        else:
            content = _parse_docx(path)

        log.info("document_parse_done", content_length=len(content))
        return [
            RawContent(
                source_type=self.source_type,
                title=path.stem,
                body=content,
                metadata={"filename": path.name},
            )
        ]
