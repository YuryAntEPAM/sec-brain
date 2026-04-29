"""Writes NoteContent to the Obsidian vault as Markdown files."""

import re
from datetime import datetime, timezone
from pathlib import Path

import structlog

from sec_brain.ai.summariser import NoteContent
from sec_brain.config import settings
from sec_brain.exceptions import VaultError
from sec_brain.sources.base import SourceType
from sec_brain.vault.embeddings import EmbeddingStore
from sec_brain.vault.linker import NoteLinker
from sec_brain.vault.templates import render_note

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# Folder name for each source type inside the vault
_SOURCE_FOLDER: dict[str, str] = {
    SourceType.OUTLOOK: "Emails",
    SourceType.TEAMS: "Teams",
    SourceType.WEB: "Web",
    SourceType.YOUTUBE: "YouTube",
    SourceType.DOCUMENT: "Documents",
}


def _slugify(text: str) -> str:
    """Convert arbitrary text to a safe filename slug.

    >>> _slugify("Hello, World! This is a Test.")
    'hello-world-this-is-a-test'
    """
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = text.strip("-")
    return text[:80]  # cap length to avoid OS path limit issues


class VaultWriter:
    """Writes structured notes to the Obsidian vault directory.

    Notes are organised under:
        <vault_path>/<Source Folder>/<YYYY-MM>/<slug>.md

    After writing, ``NoteLinker`` injects ``#tags`` and ``[[wiki-links]]``
    into the rendered Markdown so notes are connected in the Obsidian graph.
    Semantic ``[[Related]]`` links are powered by ``EmbeddingStore`` which
    keeps a local JSONL index of OpenAI embedding vectors next to the vault.

    Args:
        vault_path: Override the vault path from settings (useful in tests).
        linker: Override the ``NoteLinker`` instance (useful in tests).
        embedding_store: Override the ``EmbeddingStore`` instance.  Pass
            ``None`` explicitly to disable embedding-based linking (e.g. in
            offline tests).  When omitted a default store is created.
    """

    def __init__(
        self,
        vault_path: Path | None = None,
        linker: NoteLinker | None = None,
        embedding_store: EmbeddingStore | None = None,
        _use_default_store: bool = True,
    ) -> None:
        self._vault_path = vault_path or settings.obsidian_vault_path
        self._linker = linker or NoteLinker(vault_path=self._vault_path)
        if embedding_store is not None:
            self._embedding_store: EmbeddingStore | None = embedding_store
        elif _use_default_store:
            self._embedding_store = EmbeddingStore(vault_path=self._vault_path)
        else:
            self._embedding_store = None

    def _note_path(
        self,
        source_type: str,
        title: str,
        captured_at: datetime,
    ) -> Path:
        folder = _SOURCE_FOLDER.get(source_type, "Misc")
        month_dir = self._vault_path / folder / captured_at.strftime("%Y-%m")
        slug = _slugify(title)
        return month_dir / f"{slug}.md"

    async def write(
        self,
        source_type: str,
        note: NoteContent,
        original_url: str = "",
        metadata: dict[str, str] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Render and write a note to the vault, then inject links.

        Args:
            source_type: One of the SourceType string values.
            note: The structured NoteContent returned by Summariser.
            original_url: Source URL (optional).
            metadata: Extra source-specific metadata (sender, filename, etc.).
            overwrite: If False and the note file already exists, skip writing.

        Returns:
            The Path of the written file.

        Raises:
            VaultError: If the file cannot be written.
        """
        now = datetime.now(tz=timezone.utc)
        note_path = self._note_path(source_type, note.title, now)
        log = logger.bind(note_path=str(note_path), source_type=source_type)

        if note_path.exists() and not overwrite:
            log.info("vault_note_skipped_exists")
            return note_path

        # ---- Embedding: query before writing so we exclude the new note ----
        related_titles: list[str] = []
        if self._embedding_store is not None:
            try:
                embed_text = note.summary + "\n" + "\n".join(note.key_points)
                related_titles = await self._embedding_store.add_and_query(
                    stem=note_path.stem,
                    title=note.title,
                    text=embed_text,
                )
                log.info("vault_embedding_done", related=len(related_titles))
            except Exception as exc:
                # Embedding failures must never block note writing.
                log.warning("vault_embedding_failed", error=str(exc))

        try:
            note_path.parent.mkdir(parents=True, exist_ok=True)
            content = render_note(
                source_type=source_type,
                title=note.title,
                summary=note.summary,
                key_points=note.key_points,
                tags=note.tags,
                action_items=note.action_items,
                captured_at=now.strftime("%Y-%m-%dT%H:%M:%S"),
                original_url=original_url,
                metadata=metadata,
                extra=note.extra,
            )
            content = self._linker.process(
                markdown=content,
                tags=note.tags,
                current_stem=note_path.stem,
                related_titles=related_titles,
            )
            note_path.write_text(content, encoding="utf-8")
            # Invalidate the linker's title index so the new note is
            # visible to subsequent writes in the same session.
            self._linker.invalidate_index()
        except OSError as exc:
            log.error("vault_write_failed", error=str(exc))
            raise VaultError(f"Failed to write note to {note_path}: {exc}") from exc

        log.info("vault_note_written")
        return note_path
