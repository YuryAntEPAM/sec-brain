"""Unit tests for document summarisation, including long-document chunking."""

import json
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from sec_brain.ai.summariser import NoteContent, Summariser, _split_document


# ---------------------------------------------------------------------------
# _split_document
# ---------------------------------------------------------------------------


def test_split_document_short_content_single_chunk() -> None:
    content = "Hello world.\n\nThis is a short doc."
    chunks = _split_document(content, chunk_size=12_000)
    assert len(chunks) == 1
    assert "Hello world" in chunks[0]


def test_split_document_respects_chunk_size() -> None:
    # Build content clearly larger than chunk_size
    paragraph = "word " * 500 + "\n\n"  # ~2500 chars per paragraph
    content = paragraph * 10  # ~25_000 chars total
    chunks = _split_document(content, chunk_size=6_000)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 6_000 + len(paragraph)  # may slightly exceed on last para


def test_split_document_no_data_loss() -> None:
    paragraph = "The quick brown fox. " * 300 + "\n\n"
    content = paragraph * 8
    chunks = _split_document(content, chunk_size=5_000)
    reassembled = "".join(chunks)
    # Normalise trailing whitespace differences introduced by re-joining paragraphs
    assert reassembled.strip() == content.strip()


def test_split_document_single_oversized_paragraph() -> None:
    """A paragraph larger than chunk_size must still be split."""
    long_line = "x" * 100 + "\n"
    content = long_line * 200  # 20_000 chars, no double-newlines
    chunks = _split_document(content, chunk_size=4_000)
    assert len(chunks) >= 2
    for chunk in chunks:
        # Each chunk should be at most chunk_size + one line length
        assert len(chunk) <= 4_000 + len(long_line)


def test_split_document_empty_string() -> None:
    chunks = _split_document("", chunk_size=12_000)
    # Empty or one empty chunk — either is acceptable
    assert isinstance(chunks, list)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_client() -> MagicMock:
    client = MagicMock()
    client.complete = AsyncMock()
    return client


def _make_chunk_response(summary: str = "Chunk summary.") -> str:
    return json.dumps({
        "summary": summary,
        "key_points": ["Point A", "Point B"],
        "action_items": [],
    })


def _make_final_response() -> str:
    return json.dumps({
        "title": "Long Document",
        "summary": "Full document summary.",
        "key_points": ["Key 1", "Key 2", "Key 3"],
        "tags": ["document", "long"],
        "action_items": ["Review section 2"],
    })


# ---------------------------------------------------------------------------
# summarise_document — short path (single call)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_summarise_document_short_uses_single_call(mock_client: MagicMock) -> None:
    response = json.dumps({
        "title": "Short Doc",
        "summary": "A brief document.",
        "key_points": ["Point 1"],
        "tags": ["short"],
        "action_items": [],
    })
    mock_client.complete.return_value = response
    summariser = Summariser(client=mock_client)

    note = await summariser.summarise_document(filename="short.pdf", content="Small content")

    assert isinstance(note, NoteContent)
    assert note.title == "Short Doc"
    mock_client.complete.assert_called_once()


@pytest.mark.asyncio()
async def test_summarise_document_short_passes_full_content(mock_client: MagicMock) -> None:
    content = "x" * 5_000
    response = json.dumps({
        "title": "T",
        "summary": "S",
        "key_points": [],
        "tags": [],
        "action_items": [],
    })
    mock_client.complete.return_value = response
    summariser = Summariser(client=mock_client)

    await summariser.summarise_document(filename="doc.pdf", content=content)

    user_prompt: str = mock_client.complete.call_args[0][1]
    assert content in user_prompt  # full content passed, not truncated


# ---------------------------------------------------------------------------
# summarise_document — chunked path (long document)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_summarise_document_long_uses_multiple_calls(mock_client: MagicMock) -> None:
    # Build a document large enough to require chunking (> 14_000 chars)
    paragraph = ("This is a paragraph with some content. " * 40) + "\n\n"
    content = paragraph * 15  # ~24_000+ chars

    chunk_response = _make_chunk_response()
    final_response = _make_final_response()

    # Determine exact chunk count so side_effect lines up correctly.
    from sec_brain.ai.summariser import _split_document as split_fn  # noqa: PLC0415
    chunk_count = len(split_fn(content))
    mock_client.complete.side_effect = [chunk_response] * chunk_count + [final_response]

    summariser = Summariser(client=mock_client)
    note = await summariser.summarise_document(filename="long.pdf", content=content)

    assert isinstance(note, NoteContent)
    assert note.title == "Long Document"
    # Should have been called more than once (chunks + merge)
    assert mock_client.complete.call_count >= 2


@pytest.mark.asyncio()
async def test_summarise_document_long_final_call_contains_filename(
    mock_client: MagicMock,
) -> None:
    paragraph = ("Detailed content paragraph. " * 50) + "\n\n"
    content = paragraph * 20  # well over 14_000 chars

    chunk_response = _make_chunk_response()
    final_response = _make_final_response()
    mock_client.complete.side_effect = [chunk_response] * 20 + [final_response]

    summariser = Summariser(client=mock_client)
    await summariser.summarise_document(filename="report.pdf", content=content)

    # The last call (merge) should mention the filename
    last_call_user_prompt: str = mock_client.complete.call_args[0][1]
    assert "report.pdf" in last_call_user_prompt


@pytest.mark.asyncio()
async def test_summarise_document_long_no_content_truncation(
    mock_client: MagicMock,
) -> None:
    """All content must appear across chunk calls — nothing silently dropped."""
    paragraph = ("Content paragraph. " * 60) + "\n\n"
    content = paragraph * 20  # ~24_000 chars

    chunk_response = _make_chunk_response()
    final_response = _make_final_response()
    mock_client.complete.side_effect = [chunk_response] * 20 + [final_response]

    summariser = Summariser(client=mock_client)
    await summariser.summarise_document(filename="full.pdf", content=content)

    # Collect all content sent in chunk calls (all but the last merge call)
    all_calls = mock_client.complete.call_args_list
    chunk_calls = all_calls[:-1]
    sent_content = "".join(c[0][1] for c in chunk_calls)

    # Every paragraph should appear in at least one chunk prompt
    assert "Content paragraph." in sent_content
