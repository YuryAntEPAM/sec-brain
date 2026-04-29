"""Integration test: end-to-end web capture against real Azure OpenAI.

These tests require all env vars to be set. Run with:
    pytest tests/integration/ -m integration
"""

import pytest

from sec_brain.ai.summariser import Summariser, NoteContent
from sec_brain.sources.web import WebSource
from sec_brain.vault.writer import VaultWriter
from sec_brain.sources.base import SourceType


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_web_capture_end_to_end(tmp_path: object) -> None:
    """Fetch a public URL, summarise it, and write to a temp vault."""
    from pathlib import Path

    url = "https://en.wikipedia.org/wiki/Obsidian_(software)"
    source = WebSource()
    summariser = Summariser()
    writer = VaultWriter(vault_path=Path(str(tmp_path)))

    raw_items = await source.fetch(url=url)
    assert raw_items, "No content returned from web source"

    note = await summariser.summarise_web(url=url, content=raw_items[0].body)
    assert isinstance(note, NoteContent)
    assert note.title
    assert note.summary

    path = await writer.write(
        source_type=SourceType.WEB,
        note=note,
        original_url=url,
    )
    assert path.exists()
    content = path.read_text()
    assert "source: web" in content
