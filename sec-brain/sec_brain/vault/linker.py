"""Wiki-link and tag injection for Obsidian notes.

After a note is rendered to Markdown by ``templates.py``, ``NoteLinker``
post-processes the text to:

1. **Normalise tags** — raw AI-generated tag strings are cleaned into
   ``#kebab-case`` tokens and appended as a ``## Tags`` section.
2. **Inject wiki-links** — the vault is scanned for existing note titles;
   any title that appears (case-insensitively) in the new note's text is
   replaced with an Obsidian ``[[wiki-link]]`` and collected into a
   ``## Links`` section at the bottom of the note.

The linker never modifies the YAML frontmatter and never creates files —
it only transforms the rendered Markdown string.
"""

from __future__ import annotations

import re
from pathlib import Path

import structlog

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Tag normalisation
# ---------------------------------------------------------------------------

_TAG_STRIP_RE = re.compile(r"[^\w\s-]")
_WHITESPACE_RE = re.compile(r"[\s_]+")


def _normalise_tag(raw: str) -> str:
    """Convert a raw AI tag string to a ``#kebab-case`` Obsidian tag.

    Rules:
    - Strip leading ``#`` if present (we add it back)
    - Lowercase everything
    - Remove characters that are not word chars, spaces, or hyphens
    - Collapse whitespace / underscores to a single hyphen
    - Strip leading / trailing hyphens

    >>> _normalise_tag("  Action Items  ")
    '#action-items'
    >>> _normalise_tag("#project-x")
    '#project-x'
    >>> _normalise_tag("C++ / Python")
    '#c-python'
    """
    tag = raw.strip().lstrip("#").lower()
    tag = _TAG_STRIP_RE.sub("", tag)
    tag = _WHITESPACE_RE.sub("-", tag)
    tag = tag.strip("-")
    return f"#{tag}" if tag else ""


def normalise_tags(tags: list[str]) -> list[str]:
    """Return a deduplicated list of ``#kebab-case`` tags, dropping empties.

    Args:
        tags: Raw tag strings from ``NoteContent.tags``.

    Returns:
        Sorted, deduplicated list of normalised ``#tag`` strings.
    """
    seen: set[str] = set()
    result: list[str] = []
    for raw in tags:
        normalised = _normalise_tag(raw)
        if normalised and normalised not in seen:
            seen.add(normalised)
            result.append(normalised)
    return sorted(result)


# ---------------------------------------------------------------------------
# Vault title index
# ---------------------------------------------------------------------------

_H1_RE = re.compile(r"^#\s+(.+)", re.MULTILINE)


def _read_note_title(md_file: Path) -> str | None:
    """Return the text of the first ``# H1`` heading in *md_file*, or ``None``.

    Reads only the first 4 KB of the file to keep indexing fast even for
    large vaults — the H1 heading is always near the top of a sec-brain note.
    """
    try:
        chunk = md_file.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        return None
    m = _H1_RE.search(chunk)
    return m.group(1).strip() if m else None


def build_title_index(vault_path: Path) -> dict[str, str]:
    """Scan *vault_path* recursively and return a mapping of note title → file stem.

    The display title is read from the first ``# H1`` heading inside each
    ``.md`` file.  This ensures the index matches the real note title even
    when the filename slug doesn't round-trip perfectly (e.g. "Understanding
    Async IO" → ``understanding-async-io.md`` → "Understanding Async Io" via
    ``.title()``).  Falls back to a slug-derived title only when no H1 is found.

    Args:
        vault_path: Root path of the Obsidian vault.

    Returns:
        ``{display_title: stem}`` — e.g.
        ``{"Understanding Async IO in Python": "understanding-async-io-in-python"}``.
        The display title is what appears inside ``[[…]]`` in Obsidian.
    """
    index: dict[str, str] = {}
    if not vault_path.is_dir():
        logger.warning("vault_path_not_found", vault_path=str(vault_path))
        return index

    for md_file in vault_path.rglob("*.md"):
        stem = md_file.stem
        title = _read_note_title(md_file)
        if not title:
            # Fallback: reconstruct from slug (less accurate but better than nothing).
            title = stem.replace("-", " ").replace("_", " ").title()
        index[title] = stem

    logger.debug("vault_title_index_built", note_count=len(index))
    return index


# ---------------------------------------------------------------------------
# Wiki-link detection
# ---------------------------------------------------------------------------

# Markdown syntax that should not be modified (code fences, existing links).
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]+`")
_EXISTING_WIKILINK_RE = re.compile(r"\[\[.+?\]\]")
_EXISTING_MD_LINK_RE = re.compile(r"\[.+?\]\(.+?\)")


def _mask_protected_spans(text: str) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping ranges that must not be modified."""
    spans: list[tuple[int, int]] = []
    for pattern in (
        _CODE_FENCE_RE,
        _INLINE_CODE_RE,
        _EXISTING_WIKILINK_RE,
        _EXISTING_MD_LINK_RE,
    ):
        for m in pattern.finditer(text):
            spans.append(m.span())
    # Sort and merge overlapping spans.
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _is_in_protected_span(pos: int, spans: list[tuple[int, int]]) -> bool:
    for start, end in spans:
        if start <= pos < end:
            return True
        if start > pos:
            break
    return False


def find_linkable_titles(
    text: str,
    title_index: dict[str, str],
    current_stem: str = "",
) -> list[str]:
    """Return the subset of ``title_index`` keys that appear in *text*.

    Matches are whole-word and case-insensitive.  The note's own title
    (``current_stem``) is excluded to avoid self-links.

    Args:
        text: The rendered Markdown note body.
        title_index: Mapping of display title → file stem.
        current_stem: Stem of the note being processed (excluded from results).

    Returns:
        List of display titles found in *text*, in order of first occurrence.
    """
    protected = _mask_protected_spans(text)
    found: list[str] = []
    seen: set[str] = set()

    for display_title, stem in title_index.items():
        if stem == current_stem:
            continue
        pattern = re.compile(
            r"\b" + re.escape(display_title) + r"\b",
            re.IGNORECASE,
        )
        for m in pattern.finditer(text):
            if not _is_in_protected_span(m.start(), protected):
                if display_title not in seen:
                    seen.add(display_title)
                    found.append(display_title)
                break  # Only need one match per title.

    return found


# ---------------------------------------------------------------------------
# Main linker
# ---------------------------------------------------------------------------


class NoteLinker:
    """Post-process a rendered Markdown note to add wiki-links, a Tags section,
    and a Related section (from embedding similarity).

    Args:
        vault_path: Path to the Obsidian vault root.  Pass ``None`` to skip
            exact-title wiki-link injection (useful in tests / offline mode).
    """

    def __init__(self, vault_path: Path | None = None) -> None:
        self._vault_path = vault_path
        self._title_index: dict[str, str] | None = None

    def _get_title_index(self) -> dict[str, str]:
        """Lazily build (and cache) the vault title index."""
        if self._title_index is None:
            if self._vault_path is not None:
                self._title_index = build_title_index(self._vault_path)
            else:
                self._title_index = {}
        return self._title_index

    def invalidate_index(self) -> None:
        """Force a re-scan of the vault on the next ``process()`` call.

        Call this after writing a new note so subsequent calls pick it up.
        """
        self._title_index = None

    def process(
        self,
        markdown: str,
        tags: list[str],
        current_stem: str = "",
        related_titles: list[str] | None = None,
    ) -> str:
        """Inject wiki-links, Tags, and Related sections into *markdown*.

        Steps:
        1. Normalise ``tags`` and append a ``## Tags`` section (if any tags).
        2. Scan the vault index for titles that appear verbatim in the body;
           replace first occurrences with ``[[Title]]`` wiki-links and collect
           them in a ``## Links`` section.
        3. If ``related_titles`` are provided (from embedding similarity),
           append a ``## Related`` section with ``[[Title]]`` links for any
           title not already injected in step 2.

        The YAML frontmatter block (between the first pair of ``---`` lines)
        is never modified.

        Args:
            markdown: The rendered Markdown string from ``render_note()``.
            tags: Raw tag strings from ``NoteContent.tags``.
            current_stem: Filename stem of the note being written (used to
                exclude self-links from the index scan).
            related_titles: Pre-computed list of semantically related note
                titles from ``EmbeddingStore.add_and_query()``.  These are
                surfaced in a ``## Related`` section even when the titles do
                not appear verbatim in the note body.

        Returns:
            Modified Markdown string with tags, wiki-links, and related notes
            injected.
        """
        # ---- 1. Split frontmatter from body --------------------------------
        frontmatter, body = _split_frontmatter(markdown)

        # ---- 2. Tags section -----------------------------------------------
        normalised_tags = normalise_tags(tags)
        if normalised_tags and "## Tags" not in body:
            tags_section = "\n## Tags\n" + "  ".join(normalised_tags) + "\n"
            body = body.rstrip("\n") + "\n" + tags_section
            logger.debug("linker_tags_injected", count=len(normalised_tags))

        # ---- 3. Exact-title wiki-link injection ----------------------------
        title_index = self._get_title_index()
        linkable = find_linkable_titles(body, title_index, current_stem=current_stem)

        injected: list[str] = []
        for display_title in linkable:
            body, replaced = _replace_first_occurrence(body, display_title)
            if replaced:
                injected.append(display_title)
                logger.debug("linker_wikilink_injected", title=display_title)

        if injected:
            links_section = "\n## Links\n" + "".join(
                f"- [[{t}]]\n" for t in injected
            )
            body = body.rstrip("\n") + "\n" + links_section

        # ---- 4. Semantic Related section -----------------------------------
        if related_titles:
            # Exclude any title already surfaced as an exact-title link.
            injected_set = set(injected)
            new_related = [t for t in related_titles if t not in injected_set]
            if new_related:
                related_section = "\n## Related\n" + "".join(
                    f"- [[{t}]]\n" for t in new_related
                )
                body = body.rstrip("\n") + "\n" + related_section
                logger.debug("linker_related_injected", count=len(new_related))

        return frontmatter + body


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


_FRONTMATTER_RE = re.compile(r"\A(---\n.*?\n---\n)", re.DOTALL)


def _split_frontmatter(markdown: str) -> tuple[str, str]:
    """Split a note into its YAML frontmatter block and the rest of the body.

    Returns:
        ``(frontmatter, body)`` — if no frontmatter is found, ``frontmatter``
        is an empty string and ``body`` is the full note.
    """
    m = _FRONTMATTER_RE.match(markdown)
    if m:
        return m.group(1), markdown[m.end():]
    return "", markdown


def _replace_first_occurrence(text: str, title: str) -> tuple[str, bool]:
    """Replace the first unprotected, whole-word occurrence of *title* with ``[[title]]``.

    Returns:
        ``(modified_text, was_replaced)``
    """
    protected = _mask_protected_spans(text)
    pattern = re.compile(r"\b" + re.escape(title) + r"\b", re.IGNORECASE)

    for m in pattern.finditer(text):
        if not _is_in_protected_span(m.start(), protected):
            # Preserve the original casing of the matched text in the link label.
            wikilink = f"[[{title}]]"
            return text[: m.start()] + wikilink + text[m.end() :], True

    return text, False
