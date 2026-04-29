"""Unit tests for vault writer and template rendering."""

import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sec_brain.ai.summariser import NoteContent
from sec_brain.vault.templates import render_note
from sec_brain.vault.writer import VaultWriter, _slugify


# ---------------------------------------------------------------------------
# _slugify
# ---------------------------------------------------------------------------


def test_slugify_basic() -> None:
    assert _slugify("Hello, World!") == "hello-world"


def test_slugify_handles_special_chars() -> None:
    assert _slugify("C++ & Python: Best Practices") == "c-python-best-practices"


def test_slugify_caps_at_80_chars() -> None:
    long = "a" * 100
    assert len(_slugify(long)) <= 80


# ---------------------------------------------------------------------------
# render_note
# ---------------------------------------------------------------------------


def test_render_note_contains_frontmatter() -> None:
    md = render_note(
        source_type="web",
        title="Test Title",
        summary="Test summary.",
        key_points=["Point A"],
        tags=["test"],
        action_items=[],
        captured_at="2026-04-02T12:00:00",
        original_url="https://example.com",
    )
    assert "---" in md
    assert "source: web" in md
    assert "captured_at: 2026-04-02T12:00:00" in md
    assert "# Test Title" in md
    assert "Test summary." in md
    assert "- Point A" in md


def test_render_note_action_items_are_checkboxes() -> None:
    md = render_note(
        source_type="web",
        title="T",
        summary="S",
        key_points=[],
        tags=[],
        action_items=["Do something"],
        captured_at="2026-04-02T12:00:00",
    )
    assert "- [ ] Do something" in md


# ---------------------------------------------------------------------------
# VaultWriter.write
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_vault(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def sample_note() -> NoteContent:
    return NoteContent(
        title="Sample Note",
        summary="A sample summary.",
        key_points=["Key point"],
        tags=["sample"],
        action_items=[],
    )


@pytest.mark.asyncio()
async def test_vault_writer_creates_file(tmp_vault: Path, sample_note: NoteContent) -> None:
    writer = VaultWriter(vault_path=tmp_vault, _use_default_store=False)
    path = await writer.write(
        source_type="web",
        note=sample_note,
        original_url="https://example.com",
    )
    assert path.exists()
    content = path.read_text()
    assert "Sample Note" in content


@pytest.mark.asyncio()
async def test_vault_writer_skips_existing_without_overwrite(
    tmp_vault: Path, sample_note: NoteContent
) -> None:
    writer = VaultWriter(vault_path=tmp_vault, _use_default_store=False)
    path1 = await writer.write(source_type="web", note=sample_note)
    path1.write_text("original content")

    path2 = await writer.write(source_type="web", note=sample_note, overwrite=False)
    assert path2.read_text() == "original content"


@pytest.mark.asyncio()
async def test_vault_writer_overwrites_when_flag_set(
    tmp_vault: Path, sample_note: NoteContent
) -> None:
    writer = VaultWriter(vault_path=tmp_vault, _use_default_store=False)
    path1 = await writer.write(source_type="web", note=sample_note)
    path1.write_text("old content")

    await writer.write(source_type="web", note=sample_note, overwrite=True)
    assert "old content" not in path1.read_text()
