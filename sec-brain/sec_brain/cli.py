"""CLI entry point for sec-brain.

Commands:
    sec-brain capture web <url>        -- fetch + summarise a web page
    sec-brain capture youtube <url>    -- transcribe + summarise a YouTube video
    sec-brain capture document <path>  -- parse + summarise a local document
    sec-brain vault reindex            -- backfill embedding index for existing notes
    sec-brain vault relink             -- inject wiki-links into all existing notes
    sec-brain daemon                   -- start background sync scheduler
"""

import asyncio
import sys
from pathlib import Path

import click
import structlog

from sec_brain.ai.summariser import Summariser
from sec_brain.config import settings
from sec_brain.exceptions import SecBrainError
from sec_brain.sources.base import SourceType
from sec_brain.sources.documents import DocumentSource
from sec_brain.sources.web import WebSource
from sec_brain.sources.youtube import YouTubeSource
from sec_brain.vault.writer import VaultWriter

# Configure structlog for human-readable console output
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ]
)

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------


@click.group()
@click.version_option()
def cli() -> None:
    """sec-brain — AI-powered second brain CLI.

    Captures content from various sources, summarises it with Azure OpenAI,
    and saves structured Markdown notes to your local Obsidian vault.

    \b
    Available command groups:
      capture   Capture content from a URL or local file (one-shot)
      sync      Pull recent items from Microsoft 365 (Outlook, Teams)
      auth      Log in / out of Microsoft 365
      vault     Vault maintenance (reindex embeddings, etc.)
      daemon    Start background sync scheduler
    """


# ---------------------------------------------------------------------------
# capture group
# ---------------------------------------------------------------------------


@cli.group()
def capture() -> None:
    """Capture and summarise content from a URL or local file.

    \b
    Commands:
      web        Fetch and summarise a web page or article
      youtube    Download transcript and summarise a YouTube video.
                 Long videos (>14 k chars of transcript) are processed
                 in ~12 k-char chunks and merged into one note.
      document   Parse and summarise a local PDF or Word document.
                 Long documents (>14 k chars) are processed in ~12 k-char
                 chunks and merged into one note — no content is truncated.
    """


# ---------------------------------------------------------------------------
# capture web
# ---------------------------------------------------------------------------


@capture.command("web")
@click.argument("url")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing note.")
def capture_web(url: str, overwrite: bool) -> None:
    """Fetch and summarise a web page at URL, then save to Obsidian.

    Retrieves the main article content from URL using trafilatura,
    summarises it with Azure OpenAI, and writes a Markdown note to the
    Web/ folder of your Obsidian vault.

    \b
    Example:
      sec-brain capture web https://example.com/article
    """
    asyncio.run(_capture_web(url, overwrite=overwrite))


async def _capture_web(url: str, overwrite: bool = False) -> None:
    click.echo(f"Fetching: {url}")
    source = WebSource()
    summariser = Summariser()
    writer = VaultWriter()

    try:
        raw_items = await source.fetch(url=url)
        raw = raw_items[0]
        click.echo("Summarising with Azure OpenAI...")
        note = await summariser.summarise_web(url=url, content=raw.body)
        path = await writer.write(
            source_type=SourceType.WEB,
            note=note,
            original_url=url,
            overwrite=overwrite,
        )
        click.echo(click.style(f"Note saved: {path}", fg="green"))
    except SecBrainError as exc:
        click.echo(click.style(f"Error: {exc}", fg="red"), err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# capture youtube
# ---------------------------------------------------------------------------


@capture.command("youtube")
@click.argument("url")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing note.")
def capture_youtube(url: str, overwrite: bool) -> None:
    """Download transcript and summarise a YouTube video at URL.

    Fetches the video transcript via youtube-transcript-api (falls back to
    yt-dlp for age-restricted videos). Transcripts longer than ~14 k chars
    are split into ~12 k-char chunks, each summarised independently, then
    merged into one final note — the full video is always represented.

    \b
    Example:
      sec-brain capture youtube https://www.youtube.com/watch?v=dQw4w9WgXcQ
    """
    asyncio.run(_capture_youtube(url, overwrite=overwrite))


async def _capture_youtube(url: str, overwrite: bool = False) -> None:
    source = YouTubeSource()
    summariser = Summariser()
    writer = VaultWriter()

    try:
        raw_items = await source.fetch(url=url)
        raw = raw_items[0]
        click.echo(f"Fetching transcript for: {raw.metadata.get('video_id', url)}")
        click.echo("Summarising with Azure OpenAI...")
        note = await summariser.summarise_youtube(
            url=url,
            video_title=raw.title,
            transcript=raw.body,
        )
        path = await writer.write(
            source_type=SourceType.YOUTUBE,
            note=note,
            original_url=url,
            overwrite=overwrite,
        )
        click.echo(click.style(f"Note saved: {path}", fg="green"))
    except SecBrainError as exc:
        click.echo(click.style(f"Error: {exc}", fg="red"), err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# capture document
# ---------------------------------------------------------------------------


@capture.command("document")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing note.")
def capture_document(path: Path, overwrite: bool) -> None:
    """Parse and summarise a local PDF or Word document at PATH.

    Extracts text from the document using PyMuPDF (PDF) or python-docx
    (Word). Documents longer than ~14 k chars are split into ~12 k-char
    chunks on paragraph boundaries, each chunk summarised independently,
    then merged — no content is silently truncated regardless of length.

    \b
    Supported formats:
      .pdf   Portable Document Format
      .docx  Microsoft Word (Open XML)
      .doc   Microsoft Word (legacy)

    \b
    Example:
      sec-brain capture document ~/Downloads/report.pdf
      sec-brain capture document ~/Documents/spec.docx --overwrite
    """
    asyncio.run(_capture_document(path, overwrite=overwrite))


async def _capture_document(path: Path, overwrite: bool = False) -> None:
    source = DocumentSource()
    summariser = Summariser()
    writer = VaultWriter()

    click.echo(f"Parsing document: {path.name}")

    try:
        raw_items = await source.fetch(path=path)
        raw = raw_items[0]
        click.echo("Summarising with Azure OpenAI...")
        note = await summariser.summarise_document(filename=path.name, content=raw.body)
        path_out = await writer.write(
            source_type=SourceType.DOCUMENT,
            note=note,
            metadata={"filename": path.name},
            overwrite=overwrite,
        )
        click.echo(click.style(f"Note saved: {path_out}", fg="green"))
    except SecBrainError as exc:
        click.echo(click.style(f"Error: {exc}", fg="red"), err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# sync group
# ---------------------------------------------------------------------------


@cli.group()
def sync() -> None:
    """Sync from Microsoft 365 sources (Outlook, Teams)."""


@sync.command("emails")
@click.option("--hours", default=24, show_default=True, help="How many hours back to fetch.")
@click.option("--max", "max_emails", default=20, show_default=True, help="Max emails to process.")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing notes.")
def sync_emails(hours: int, max_emails: int, overwrite: bool) -> None:
    """Fetch recent Outlook emails and save summaries to Obsidian."""
    asyncio.run(_sync_emails(hours=hours, max_emails=max_emails, overwrite=overwrite))


async def _sync_emails(hours: int, max_emails: int, overwrite: bool) -> None:
    from sec_brain.sources.outlook import OutlookSource

    click.echo(f"Fetching emails from the last {hours}h (max {max_emails})...")
    source = OutlookSource()
    summariser = Summariser()
    writer = VaultWriter()

    try:
        raw_items = await source.fetch(hours_back=hours, max_emails=max_emails)
    except SecBrainError as exc:
        click.echo(click.style(f"Error fetching emails: {exc}", fg="red"), err=True)
        sys.exit(1)

    if not raw_items:
        click.echo("No new emails found.")
        return

    click.echo(f"Found {len(raw_items)} email(s). Summarising...")
    saved = 0
    for raw in raw_items:
        try:
            note = await summariser.summarise_email(
                sender=raw.metadata.get("sender", ""),
                subject=raw.metadata.get("subject", raw.title),
                date=raw.metadata.get("date", ""),
                body=raw.body,
            )
            await writer.write(
                source_type=SourceType.OUTLOOK,
                note=note,
                original_url=raw.original_url,
                metadata=raw.metadata,
                overwrite=overwrite,
            )
            saved += 1
            click.echo(f"  Saved: {note.title}")
        except SecBrainError as exc:
            click.echo(click.style(f"  Skipped '{raw.title}': {exc}", fg="yellow"))

    click.echo(click.style(f"\nDone. {saved}/{len(raw_items)} notes saved.", fg="green"))


@sync.command("teams")
@click.option("--hours", default=24, show_default=True, help="How many hours back to fetch.")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing notes.")
def sync_teams(hours: int, overwrite: bool) -> None:
    """Fetch recent Teams chats and meeting transcripts, save to Obsidian."""
    asyncio.run(_sync_teams(hours=hours, overwrite=overwrite))


async def _sync_teams(hours: int, overwrite: bool) -> None:
    from sec_brain.sources.teams import TeamsSource

    click.echo(f"Fetching Teams chats and meetings from the last {hours}h...")
    source = TeamsSource()
    summariser = Summariser()
    writer = VaultWriter()

    try:
        raw_items = await source.fetch(hours_back=hours)
    except SecBrainError as exc:
        click.echo(click.style(f"Error fetching Teams data: {exc}", fg="red"), err=True)
        sys.exit(1)

    if not raw_items:
        click.echo("No new Teams activity found.")
        return

    click.echo(f"Found {len(raw_items)} item(s). Summarising...")
    saved = 0
    for raw in raw_items:
        try:
            note = await summariser.summarise_teams(
                title=raw.title,
                date=raw.metadata.get("date", ""),
                content=raw.body,
                content_type=raw.metadata.get("content_type", "chat"),
            )
            await writer.write(
                source_type=SourceType.TEAMS,
                note=note,
                original_url=raw.original_url,
                metadata=raw.metadata,
                overwrite=overwrite,
            )
            saved += 1
            click.echo(f"  Saved: {note.title}")
        except SecBrainError as exc:
            click.echo(click.style(f"  Skipped '{raw.title}': {exc}", fg="yellow"))

    click.echo(click.style(f"\nDone. {saved}/{len(raw_items)} notes saved.", fg="green"))


# ---------------------------------------------------------------------------
# auth command — login / logout
# ---------------------------------------------------------------------------


@cli.group()
def auth() -> None:
    """Manage Microsoft 365 authentication."""


@auth.command("login")
def auth_login() -> None:
    """Authenticate with Microsoft 365 (opens browser for device code flow)."""
    asyncio.run(_auth_login())


async def _auth_login() -> None:
    from sec_brain.auth.graph_auth import get_access_token
    try:
        await get_access_token()
    except SecBrainError as exc:
        click.echo(click.style(f"Login failed: {exc}", fg="red"), err=True)
        sys.exit(1)


@auth.command("logout")
def auth_logout() -> None:
    """Remove cached Microsoft 365 credentials."""
    from sec_brain.auth.graph_auth import _clear_token_cache
    _clear_token_cache()
    click.echo("Logged out — token cache cleared.")


# ---------------------------------------------------------------------------
# vault group
# ---------------------------------------------------------------------------


@cli.group()
def vault() -> None:
    """Vault maintenance commands.

    \b
    Commands:
      reindex   Backfill the embedding index for all existing notes
      relink    Inject wiki-links and tags into all existing notes
    """


@vault.command("reindex")
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Show which notes would be indexed without making API calls.",
)
def vault_reindex(dry_run: bool) -> None:
    """Backfill the semantic embedding index for all existing vault notes.

    Scans every .md file in the Obsidian vault, skips notes that are already
    in the embedding index, and calls the OpenAI embeddings API for the rest.
    Run this once after upgrading to add semantic [[Related]] links to future
    captures.

    \b
    Example:
      sec-brain vault reindex
      sec-brain vault reindex --dry-run
    """
    asyncio.run(_vault_reindex(dry_run=dry_run))


async def _vault_reindex(dry_run: bool = False) -> None:
    from sec_brain.vault.embeddings import EmbeddingStore
    from sec_brain.vault.linker import _read_note_title

    vault_path = settings.obsidian_vault_path
    if not vault_path.is_dir():
        click.echo(click.style(f"Vault not found: {vault_path}", fg="red"), err=True)
        sys.exit(1)

    store = EmbeddingStore(vault_path=vault_path)
    md_files = sorted(vault_path.rglob("*.md"))
    click.echo(f"Found {len(md_files)} notes in vault.")

    skipped = indexed = 0
    for md_file in md_files:
        stem = md_file.stem
        if store.is_indexed(stem):
            skipped += 1
            continue

        title = _read_note_title(md_file) or stem.replace("-", " ").title()
        # Extract summary from note body (text after frontmatter).
        raw = md_file.read_text(encoding="utf-8", errors="replace")
        parts = raw.split("---", 2)
        body = parts[2] if len(parts) >= 3 else raw

        if dry_run:
            click.echo(f"  [dry-run] would index: {title}")
            indexed += 1
            continue

        try:
            await store.backfill(stem=stem, title=title, text=body[:8_000])
            click.echo(f"  Indexed: {title}")
            indexed += 1
        except SecBrainError as exc:
            click.echo(click.style(f"  Failed '{title}': {exc}", fg="yellow"))

    label = "would index" if dry_run else "indexed"
    click.echo(
        click.style(
            f"\nDone. {indexed} {label}, {skipped} already in index.",
            fg="green",
        )
    )


# ---------------------------------------------------------------------------
# vault relink
# ---------------------------------------------------------------------------


@vault.command("relink")
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Simulate the run and show which notes would change, without writing files.",
)
@click.option(
    "--verbose",
    is_flag=True,
    default=False,
    help="Print per-note match details (which titles were found in each note).",
)
def vault_relink(dry_run: bool, verbose: bool) -> None:
    """Inject wiki-links and tags into all existing vault notes.

    Scans every .md file in the Obsidian vault and re-runs the NoteLinker
    post-processor on each note.  This adds ``## Links`` sections with
    ``[[wiki-links]]`` wherever a note title appears verbatim in another
    note's body, and ``## Tags`` sections for any ``#tag`` lines found in
    the frontmatter.

    Notes that already contain a ``## Links`` section are skipped to avoid
    duplication.  Run this once after upgrading from a version that did not
    yet support the Links feature, or after bulk-importing notes.

    \b
    Example:
      sec-brain vault relink
      sec-brain vault relink --dry-run
      sec-brain vault relink --verbose
    """
    asyncio.run(_vault_relink(dry_run=dry_run, verbose=verbose))


async def _vault_relink(dry_run: bool = False, verbose: bool = False) -> None:
    import re as _re

    from sec_brain.vault.embeddings import EmbeddingStore
    from sec_brain.vault.linker import (
        NoteLinker,
        _read_note_title,
        _split_frontmatter,
        build_title_index,
        find_linkable_titles,
    )

    vault_path = settings.obsidian_vault_path
    if not vault_path.is_dir():
        click.echo(click.style(f"Vault not found: {vault_path}", fg="red"), err=True)
        sys.exit(1)

    linker = NoteLinker(vault_path=vault_path)
    title_index = build_title_index(vault_path)
    embedding_store = EmbeddingStore(vault_path=vault_path)
    md_files = sorted(vault_path.rglob("*.md"))
    click.echo(f"Found {len(md_files)} notes in vault.")

    updated = skipped = 0
    for md_file in md_files:
        stem = md_file.stem
        raw = md_file.read_text(encoding="utf-8", errors="replace")

        # Skip notes that already have both linking sections to avoid duplication.
        _, body = _split_frontmatter(raw)
        already_has_links = "## Links" in body
        already_has_related = "## Related" in body
        if already_has_links and already_has_related:
            if verbose:
                title = _read_note_title(md_file) or stem
                click.echo(f"  [skip]    {title} — already has ## Links and ## Related")
            skipped += 1
            continue

        # Extract tags from YAML frontmatter (tags: [...] line).
        tags: list[str] = []
        frontmatter_block = raw.split("---", 2)
        if len(frontmatter_block) >= 3:
            tag_match = _re.search(
                r"^tags:\s*\[([^\]]*)\]", frontmatter_block[1], _re.MULTILINE
            )
            if tag_match:
                tags = [
                    t.strip().strip("\"'")
                    for t in tag_match.group(1).split(",")
                    if t.strip()
                ]

        # Query embedding store for semantically related notes.
        related_titles: list[str] = []
        if not already_has_related and embedding_store.is_indexed(stem):
            related_titles = embedding_store.query(stem=stem)

        # Simulate what the linker would inject, for dry-run and verbose.
        linkable = find_linkable_titles(body, title_index, current_stem=stem)
        title = _read_note_title(md_file) or stem

        if dry_run:
            injections = [f"[[{t}]]" for t in linkable] + [
                f"[[{t}]] (related)" for t in related_titles if t not in linkable
            ]
            if injections:
                click.echo(
                    f"  [dry-run] {title} — would inject: "
                    + ", ".join(injections)
                )
                updated += 1
            else:
                if verbose:
                    click.echo(f"  [dry-run] {title} — no matches")
                skipped += 1
            continue

        processed = linker.process(
            markdown=raw,
            tags=tags,
            current_stem=stem,
            related_titles=related_titles,
        )

        if processed != raw:
            try:
                md_file.write_text(processed, encoding="utf-8")
                if verbose:
                    all_injected = [f"[[{t}]]" for t in linkable] + [
                        f"[[{t}]] (related)" for t in related_titles
                    ]
                    suffix = f" — {', '.join(all_injected)}" if all_injected else ""
                    click.echo(f"  Relinked: {title}{suffix}")
                else:
                    click.echo(f"  Relinked: {title}")
                updated += 1
            except OSError as exc:
                click.echo(
                    click.style(f"  Failed to write '{stem}': {exc}", fg="yellow")
                )
        else:
            if verbose:
                click.echo(f"  [no-op]   {title} — nothing to inject")
            skipped += 1

    # Invalidate linker index so it picks up any new links written this session.
    linker.invalidate_index()

    label = "would relink" if dry_run else "relinked"
    click.echo(
        click.style(
            f"\nDone. {updated} {label}, {skipped} unchanged.",
            fg="green",
        )
    )


# ---------------------------------------------------------------------------
# daemon (placeholder for Phase 5)
# ---------------------------------------------------------------------------


@cli.command()
def daemon() -> None:
    """Start the background sync scheduler (emails, Teams)."""
    click.echo("Starting background sync daemon... (Phase 5 — not yet implemented)")
    click.echo("Run 'sec-brain sync emails' or 'sec-brain sync teams' manually for now.")


if __name__ == "__main__":
    cli()
