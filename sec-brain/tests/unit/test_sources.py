"""Unit tests for Outlook and Teams source connectors."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sec_brain.sources.outlook import OutlookSource, _strip_html
from sec_brain.sources.teams import TeamsSource, _vtt_to_text
from sec_brain.sources.base import SourceType


# ---------------------------------------------------------------------------
# _strip_html
# ---------------------------------------------------------------------------


def test_strip_html_removes_tags() -> None:
    assert _strip_html("<p>Hello <b>World</b></p>") == "Hello World"


def test_strip_html_decodes_entities() -> None:
    assert "&amp;" not in _strip_html("AT&amp;T")
    assert "AT&T" in _strip_html("AT&amp;T")


def test_strip_html_handles_empty() -> None:
    assert _strip_html("") == ""


# ---------------------------------------------------------------------------
# _vtt_to_text
# ---------------------------------------------------------------------------


def test_vtt_to_text_strips_header_and_timestamps() -> None:
    vtt = """WEBVTT

1
00:00:01.000 --> 00:00:04.000
<v John>Hello everyone

2
00:00:05.000 --> 00:00:08.000
<v Jane>Thanks for joining
"""
    result = _vtt_to_text(vtt)
    assert "Hello everyone" in result
    assert "Thanks for joining" in result
    assert "WEBVTT" not in result
    assert "-->" not in result


# ---------------------------------------------------------------------------
# OutlookSource.fetch
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_graph_response() -> list[dict[str, object]]:
    return [
        {
            "id": "msg-001",
            "subject": "Project Update",
            "from": {"emailAddress": {"name": "Alice", "address": "alice@company.com"}},
            "receivedDateTime": "2026-04-02T09:00:00Z",
            "body": {"content": "<p>Here is the project update.</p>"},
            "bodyPreview": "Here is the project update.",
            "webLink": "https://outlook.office.com/mail/id/msg-001",
        }
    ]


@pytest.mark.asyncio()
async def test_outlook_fetch_returns_raw_content(
    mock_graph_response: list[dict[str, object]],
) -> None:
    with (
        patch("sec_brain.sources.outlook.get_access_token", new=AsyncMock(return_value="fake-token")),
        patch("httpx.AsyncClient") as mock_client_cls,
    ):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"value": mock_graph_response}

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        source = OutlookSource()
        results = await source.fetch(hours_back=24)

    assert len(results) == 1
    item = results[0]
    assert item.source_type == SourceType.OUTLOOK
    assert item.title == "Project Update"
    assert item.metadata["sender"] == "Alice <alice@company.com>"
    assert "project update" in item.body.lower()


@pytest.mark.asyncio()
async def test_outlook_fetch_raises_on_api_error() -> None:
    from sec_brain.exceptions import GraphAPIError

    with (
        patch("sec_brain.sources.outlook.get_access_token", new=AsyncMock(return_value="fake-token")),
        patch("httpx.AsyncClient") as mock_client_cls,
    ):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        source = OutlookSource()
        with pytest.raises(GraphAPIError, match="401"):
            await source.fetch()
