"""Unit tests for the Summariser class."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sec_brain.ai.summariser import NoteContent, Summariser, _parse_json_response
from sec_brain.exceptions import SummarisationError


# ---------------------------------------------------------------------------
# _parse_json_response
# ---------------------------------------------------------------------------


def test_parse_json_response_plain_json() -> None:
    raw = '{"title": "Test", "summary": "A test.", "key_points": [], "tags": [], "action_items": []}'
    result = _parse_json_response(raw)
    assert result["title"] == "Test"


def test_parse_json_response_strips_markdown_fences() -> None:
    raw = '```json\n{"title": "Fenced"}\n```'
    result = _parse_json_response(raw)
    assert result["title"] == "Fenced"


def test_parse_json_response_raises_on_invalid_json() -> None:
    with pytest.raises(SummarisationError, match="non-JSON"):
        _parse_json_response("not json at all")


def test_parse_json_response_raises_on_list() -> None:
    with pytest.raises(SummarisationError, match="Expected JSON object"):
        _parse_json_response("[1, 2, 3]")


# ---------------------------------------------------------------------------
# Summariser.summarise_web
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_client() -> MagicMock:
    client = MagicMock()
    client.complete = AsyncMock()
    return client


@pytest.fixture()
def sample_ai_response() -> str:
    return json.dumps({
        "title": "Test Article",
        "summary": "This is a test summary.",
        "key_points": ["Point 1", "Point 2"],
        "tags": ["testing", "sample"],
        "action_items": ["Follow up on point 1"],
    })


@pytest.mark.asyncio()
async def test_summarise_web_returns_note_content(
    mock_client: MagicMock,
    sample_ai_response: str,
) -> None:
    mock_client.complete.return_value = sample_ai_response
    summariser = Summariser(client=mock_client)

    note = await summariser.summarise_web(url="https://example.com", content="Some content")

    assert isinstance(note, NoteContent)
    assert note.title == "Test Article"
    assert note.summary == "This is a test summary."
    assert "testing" in note.tags
    assert len(note.key_points) == 2


@pytest.mark.asyncio()
async def test_summarise_web_truncates_long_content(
    mock_client: MagicMock,
    sample_ai_response: str,
) -> None:
    mock_client.complete.return_value = sample_ai_response
    summariser = Summariser(client=mock_client)
    long_content = "x" * 20_000

    await summariser.summarise_web(url="https://example.com", content=long_content)

    call_args = mock_client.complete.call_args
    user_prompt: str = call_args[0][1]
    # Content should be truncated to 12_000 chars in the prompt
    assert len(user_prompt) < 14_000
