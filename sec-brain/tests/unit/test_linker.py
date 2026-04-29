"""Unit tests for vault/linker.py — tag normalisation, title indexing, and wiki-link injection."""

from pathlib import Path

import pytest

from sec_brain.vault.linker import (
    NoteLinker,
    _normalise_tag,
    _read_note_title,
    _replace_first_occurrence,
    _split_frontmatter,
    build_title_index,
    find_linkable_titles,
    normalise_tags,
)


# ---------------------------------------------------------------------------
# _normalise_tag
# ---------------------------------------------------------------------------


def test_normalise_tag_strips_leading_hash() -> None:
    assert _normalise_tag("#project-x") == "#project-x"


def test_normalise_tag_lowercases_and_kebabs() -> None:
    assert _normalise_tag("Action Items") == "#action-items"


def test_normalise_tag_removes_special_chars() -> None:
    assert _normalise_tag("C++ / Python") == "#c-python"


def test_normalise_tag_empty_string_returns_empty() -> None:
    assert _normalise_tag("   ") == ""


def test_normalise_tag_trims_hyphens() -> None:
    assert _normalise_tag("---hello---") == "#hello"


# ---------------------------------------------------------------------------
# normalise_tags
# ---------------------------------------------------------------------------


def test_normalise_tags_deduplicates() -> None:
    result = normalise_tags(["meeting", "Meeting", "#meeting"])
    assert result == ["#meeting"]


def test_normalise_tags_sorts_output() -> None:
    result = normalise_tags(["zebra", "apple", "mango"])
    assert result == ["#apple", "#mango", "#zebra"]


def test_normalise_tags_drops_empty() -> None:
    result = normalise_tags(["", "  ", "valid-tag"])
    assert result == ["#valid-tag"]


def test_normalise_tags_empty_input() -> None:
    assert normalise_tags([]) == []


# ---------------------------------------------------------------------------
# _read_note_title
# ---------------------------------------------------------------------------


def test_read_note_title_extracts_h1(tmp_path: Path) -> None:
    f = tmp_path / "note.md"
    f.write_text("---\nsource: web\n---\n\n# Understanding Async IO in Python\n\nBody.")
    assert _read_note_title(f) == "Understanding Async IO in Python"


def test_read_note_title_returns_none_when_no_h1(tmp_path: Path) -> None:
    f = tmp_path / "note.md"
    f.write_text("No heading here, just prose.")
    assert _read_note_title(f) is None


def test_read_note_title_returns_none_for_missing_file(tmp_path: Path) -> None:
    assert _read_note_title(tmp_path / "ghost.md") is None


def test_read_note_title_trims_whitespace(tmp_path: Path) -> None:
    f = tmp_path / "note.md"
    f.write_text("#   Spaced Title   \n\nBody.")
    assert _read_note_title(f) == "Spaced Title"


# ---------------------------------------------------------------------------
# build_title_index
# ---------------------------------------------------------------------------


def test_build_title_index_returns_empty_for_missing_vault(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent"
    assert build_title_index(missing) == {}


def test_build_title_index_uses_h1_heading(tmp_path: Path) -> None:
    # Filename slug would give "Understanding Async Io In Python" via .title(),
    # but H1 heading preserves the correct casing ("IO").
    f = tmp_path / "understanding-async-io-in-python.md"
    f.write_text("# Understanding Async IO in Python\n\nBody.")

    index = build_title_index(tmp_path)

    assert "Understanding Async IO in Python" in index
    assert "Understanding Async Io In Python" not in index


def test_build_title_index_falls_back_to_slug_when_no_h1(tmp_path: Path) -> None:
    f = tmp_path / "my-note.md"
    f.write_text("No heading, just prose.")

    index = build_title_index(tmp_path)

    assert "My Note" in index  # slug-derived fallback


def test_build_title_index_indexes_md_files(tmp_path: Path) -> None:
    (tmp_path / "my-note.md").write_text("# My Note")
    (tmp_path / "another-note.md").write_text("# Another Note")
    (tmp_path / "readme.txt").write_text("ignored")

    index = build_title_index(tmp_path)

    assert "My Note" in index
    assert "Another Note" in index
    assert len(index) == 2


def test_build_title_index_recurses_subdirectories(tmp_path: Path) -> None:
    subdir = tmp_path / "Web" / "2026-04"
    subdir.mkdir(parents=True)
    (subdir / "cool-article.md").write_text("# Cool Article")

    index = build_title_index(tmp_path)

    assert "Cool Article" in index


# ---------------------------------------------------------------------------
# _split_frontmatter
# ---------------------------------------------------------------------------


def test_split_frontmatter_with_frontmatter() -> None:
    md = "---\nsource: web\n---\n# Title\n\nBody here."
    fm, body = _split_frontmatter(md)
    assert fm == "---\nsource: web\n---\n"
    assert body == "# Title\n\nBody here."


def test_split_frontmatter_without_frontmatter() -> None:
    md = "# Title\n\nNo frontmatter."
    fm, body = _split_frontmatter(md)
    assert fm == ""
    assert body == md


# ---------------------------------------------------------------------------
# find_linkable_titles
# ---------------------------------------------------------------------------


def test_find_linkable_titles_basic_match() -> None:
    text = "This note mentions Python Basics and also refers to Django Setup."
    index = {"Python Basics": "python-basics", "Django Setup": "django-setup"}
    found = find_linkable_titles(text, index)
    assert "Python Basics" in found
    assert "Django Setup" in found


def test_find_linkable_titles_case_insensitive() -> None:
    text = "We discussed python basics today."
    index = {"Python Basics": "python-basics"}
    found = find_linkable_titles(text, index)
    assert "Python Basics" in found


def test_find_linkable_titles_excludes_current_stem() -> None:
    text = "Python Basics is referenced here."
    index = {"Python Basics": "python-basics"}
    found = find_linkable_titles(text, index, current_stem="python-basics")
    assert found == []


def test_find_linkable_titles_skips_existing_wikilinks() -> None:
    text = "See [[Python Basics]] for details."
    index = {"Python Basics": "python-basics"}
    # Title is inside an existing wikilink — should not be re-matched.
    found = find_linkable_titles(text, index)
    assert found == []


def test_find_linkable_titles_skips_inline_code() -> None:
    text = "Use `Python Basics` as the module name."
    index = {"Python Basics": "python-basics"}
    found = find_linkable_titles(text, index)
    assert found == []


def test_find_linkable_titles_no_partial_word_match() -> None:
    # "Basics" alone should not match "Python Basics".
    text = "Basics are important."
    index = {"Python Basics": "python-basics"}
    found = find_linkable_titles(text, index)
    assert found == []


# ---------------------------------------------------------------------------
# _replace_first_occurrence
# ---------------------------------------------------------------------------


def test_replace_first_occurrence_replaces_first_only() -> None:
    text = "Python Basics intro. Later Python Basics again."
    result, replaced = _replace_first_occurrence(text, "Python Basics")
    assert replaced is True
    assert result.count("[[Python Basics]]") == 1
    assert result.count("Python Basics") == 2  # one plain + one as part of [[...]]


def test_replace_first_occurrence_no_match() -> None:
    text = "Nothing relevant here."
    result, replaced = _replace_first_occurrence(text, "Python Basics")
    assert replaced is False
    assert result == text


# ---------------------------------------------------------------------------
# NoteLinker.process — integration-level tests
# ---------------------------------------------------------------------------

_SAMPLE_MARKDOWN = """\
---
source: web
captured_at: 2026-04-02T12:00:00
tags: [python, web]
---

# My Test Note

## Summary
This note covers Python Basics and some web development tips.

## Key Points
- Django Setup is important
- Testing matters
"""


def test_linker_process_adds_tags_section() -> None:
    linker = NoteLinker(vault_path=None)
    result = linker.process(_SAMPLE_MARKDOWN, tags=["python", "web-dev"])
    assert "## Tags" in result
    assert "#python" in result
    assert "#web-dev" in result


def test_linker_process_no_tags_skips_section() -> None:
    linker = NoteLinker(vault_path=None)
    result = linker.process(_SAMPLE_MARKDOWN, tags=[])
    assert "## Tags" not in result


def test_linker_process_injects_wikilinks(tmp_path: Path) -> None:
    # Create an existing note in the vault.
    note_dir = tmp_path / "Web" / "2026-03"
    note_dir.mkdir(parents=True)
    (note_dir / "python-basics.md").write_text("# Python Basics")
    (note_dir / "django-setup.md").write_text("# Django Setup")

    linker = NoteLinker(vault_path=tmp_path)
    result = linker.process(
        _SAMPLE_MARKDOWN,
        tags=["python"],
        current_stem="my-test-note",
    )

    assert "[[Python Basics]]" in result
    assert "[[Django Setup]]" in result
    assert "## Links" in result


def test_linker_process_does_not_self_link(tmp_path: Path) -> None:
    note_dir = tmp_path / "Web" / "2026-03"
    note_dir.mkdir(parents=True)
    (note_dir / "my-test-note.md").write_text("# My Test Note")

    linker = NoteLinker(vault_path=tmp_path)
    result = linker.process(
        _SAMPLE_MARKDOWN,
        tags=[],
        current_stem="my-test-note",
    )

    assert "[[My Test Note]]" not in result


def test_linker_process_frontmatter_unchanged() -> None:
    linker = NoteLinker(vault_path=None)
    result = linker.process(_SAMPLE_MARKDOWN, tags=["tag1"])
    # Frontmatter must be at the very start and unchanged.
    assert result.startswith("---\nsource: web\n")


def test_linker_invalidate_index(tmp_path: Path) -> None:
    linker = NoteLinker(vault_path=tmp_path)
    # Trigger index build with empty vault.
    _ = linker._get_title_index()
    assert linker._title_index == {}

    # Add a new note and invalidate.
    (tmp_path / "new-note.md").write_text("# New Note")
    linker.invalidate_index()

    index = linker._get_title_index()
    assert "New Note" in index
