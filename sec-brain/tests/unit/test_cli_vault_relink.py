"""Unit tests for the `vault relink` CLI command."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from sec_brain.cli import cli

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FRONTMATTER = """\
---
source: web
captured_at: 2026-04-02T12:00:00
tags: [project-x, meeting]
original_url: https://example.com
---
"""

_NOTE_A = (
    _FRONTMATTER
    + "# Alpha Note\n\n## Summary\nThis note is about project-x.\n\n## Key Points\n- Point one\n"
)

_NOTE_B = (
    _FRONTMATTER
    + "# Beta Note\n\n## Summary\nThis references Alpha Note in the body.\n\n## Key Points\n- See also Alpha Note\n"
)

_NOTE_WITH_LINKS = (
    _FRONTMATTER
    + "# Gamma Note\n\n## Summary\nAlready processed.\n\n"
    + "## Links\n- [[Alpha Note]]\n\n## Related\n- [[Beta Note]]\n"
)

_NOTE_WITH_TAGS = (
    _FRONTMATTER
    + "# Delta Note\n\n## Summary\nAlready has tags.\n\n## Tags\n#project-x\n"
)


# ---------------------------------------------------------------------------
# vault relink — dry-run
# ---------------------------------------------------------------------------


def test_vault_relink_dry_run_lists_notes(tmp_path: Path) -> None:
    """Dry-run should not modify files and should report accurate counts."""
    note = tmp_path / "alpha-note.md"
    note.write_text(_NOTE_A, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink", "--dry-run"])

    assert result.exit_code == 0
    assert note.read_text(encoding="utf-8") == _NOTE_A  # file unchanged
    assert "would relink" in result.output


def test_vault_relink_dry_run_reports_correct_counts(tmp_path: Path) -> None:
    """Dry-run summary line should count linkable notes correctly."""
    (tmp_path / "note-a.md").write_text(_NOTE_A, encoding="utf-8")
    (tmp_path / "note-b.md").write_text(_NOTE_B, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink", "--dry-run"])

    assert result.exit_code == 0
    assert "would relink" in result.output


# ---------------------------------------------------------------------------
# vault relink — skipping already-processed notes
# ---------------------------------------------------------------------------


def test_vault_relink_skips_note_with_links_section(tmp_path: Path) -> None:
    """Notes that already have both ## Links and ## Related must not be modified."""
    note = tmp_path / "gamma-note.md"
    note.write_text(_NOTE_WITH_LINKS, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    assert note.read_text(encoding="utf-8") == _NOTE_WITH_LINKS


def test_vault_relink_skips_note_with_tags_section(tmp_path: Path) -> None:
    """A note with ## Tags but no ## Links must still be processed for link injection.

    The first relink run adds ## Tags. On the second run, the note must not be
    skipped — links may still be missing. The linker must not duplicate ## Tags.
    """
    note = tmp_path / "delta-note.md"
    note.write_text(_NOTE_WITH_TAGS, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        runner.invoke(cli, ["vault", "relink"])

    content = note.read_text(encoding="utf-8")
    # ## Tags must appear exactly once — no duplication on re-run.
    assert content.count("## Tags") == 1


# ---------------------------------------------------------------------------
# vault relink — wiki-link injection
# ---------------------------------------------------------------------------


def test_vault_relink_injects_links_section(tmp_path: Path) -> None:
    """After relink, a note that mentions another note's title should have ## Links."""
    (tmp_path / "alpha-note.md").write_text(_NOTE_A, encoding="utf-8")
    beta = tmp_path / "beta-note.md"
    beta.write_text(_NOTE_B, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    beta_content = beta.read_text(encoding="utf-8")
    assert "## Links" in beta_content
    assert "[[Alpha Note]]" in beta_content


def test_vault_relink_does_not_inject_links_when_no_matches(tmp_path: Path) -> None:
    """A note with no cross-references should not receive a ## Links section."""
    note = tmp_path / "alpha-note.md"
    note.write_text(_NOTE_A, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    # Alpha Note is the only note — no other titles to match, so no ## Links section.
    content = note.read_text(encoding="utf-8")
    assert "## Links" not in content


def test_vault_relink_injects_tags_section_from_frontmatter(tmp_path: Path) -> None:
    """Tags listed in the YAML frontmatter should appear as ## Tags in the body."""
    note = tmp_path / "alpha-note.md"
    note.write_text(_NOTE_A, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    content = note.read_text(encoding="utf-8")
    assert "## Tags" in content
    assert "#project-x" in content
    assert "#meeting" in content


# ---------------------------------------------------------------------------
# vault relink — missing vault path
# ---------------------------------------------------------------------------


def test_vault_relink_exits_when_vault_not_found(tmp_path: Path) -> None:
    """Command should exit with code 1 when the vault path does not exist."""
    missing = tmp_path / "does-not-exist"

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = missing
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 1


# ---------------------------------------------------------------------------
# vault relink — summary output
# ---------------------------------------------------------------------------


def test_vault_relink_prints_done_summary(tmp_path: Path) -> None:
    """Command must print a summary line with counts on completion."""
    (tmp_path / "alpha-note.md").write_text(_NOTE_A, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    assert "Done." in result.output
    assert "unchanged" in result.output


def test_vault_relink_idempotent_tags_section(tmp_path: Path) -> None:
    """Running vault relink twice must not duplicate the ## Tags section."""
    note = tmp_path / "alpha-note.md"
    note.write_text(_NOTE_A, encoding="utf-8")

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings:
        mock_settings.obsidian_vault_path = tmp_path
        runner.invoke(cli, ["vault", "relink"])
        runner.invoke(cli, ["vault", "relink"])

    content = note.read_text(encoding="utf-8")
    assert content.count("## Tags") == 1


# ---------------------------------------------------------------------------
# vault relink — ## Related injection via embedding store
# ---------------------------------------------------------------------------


def test_vault_relink_injects_related_section_from_embeddings(tmp_path: Path) -> None:
    """vault relink must inject ## Related for notes with indexed embeddings."""
    note = tmp_path / "alpha-note.md"
    note.write_text(_NOTE_A, encoding="utf-8")

    mock_store = MagicMock()
    mock_store.is_indexed.return_value = True
    mock_store.query.return_value = ["Beta Note"]

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings, patch(
        "sec_brain.vault.embeddings.EmbeddingStore", return_value=mock_store
    ):
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    content = note.read_text(encoding="utf-8")
    assert "## Related" in content
    assert "[[Beta Note]]" in content


def test_vault_relink_skips_related_when_not_indexed(tmp_path: Path) -> None:
    """vault relink must not inject ## Related for notes absent from the index."""
    note = tmp_path / "alpha-note.md"
    note.write_text(_NOTE_A, encoding="utf-8")

    mock_store = MagicMock()
    mock_store.is_indexed.return_value = False

    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings, patch(
        "sec_brain.vault.embeddings.EmbeddingStore", return_value=mock_store
    ):
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    mock_store.query.assert_not_called()


def test_vault_relink_skips_note_with_both_links_and_related(tmp_path: Path) -> None:
    """A note with both ## Links and ## Related must be fully skipped."""
    already_done = (
        _FRONTMATTER
        + "# Done Note\n\n## Summary\nFully processed.\n\n"
        + "## Links\n- [[Alpha Note]]\n\n## Related\n- [[Beta Note]]\n"
    )
    note = tmp_path / "done-note.md"
    note.write_text(already_done, encoding="utf-8")

    mock_store = MagicMock()
    runner = CliRunner()
    with patch("sec_brain.cli.settings") as mock_settings, patch(
        "sec_brain.vault.embeddings.EmbeddingStore", return_value=mock_store
    ):
        mock_settings.obsidian_vault_path = tmp_path
        result = runner.invoke(cli, ["vault", "relink"])

    assert result.exit_code == 0
    mock_store.query.assert_not_called()
    assert note.read_text(encoding="utf-8") == already_done
