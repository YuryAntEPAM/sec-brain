"""Local embedding index for semantic wiki-link matching.

Architecture
------------
Embeddings are persisted as a newline-delimited JSON file
(``embeddings.jsonl``) stored alongside the vault at::

    <vault_path>/../.sec-brain-index/embeddings.jsonl

Each line is one JSON object::

    {"stem": "my-note-slug", "title": "My Note Title", "vector": [0.123, ...]}

On every new note write, ``EmbeddingStore``:

1. Calls ``AzureAIClient.embed()`` on the note's summary + title.
2. Appends the result to the JSONL file.
3. Runs cosine similarity against all stored vectors.
4. Returns the top-k most similar note titles (excluding the current note).

No external vector database is needed — at vault sizes up to ~10 000 notes
a NumPy matrix multiply over a flat file is sub-millisecond.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import structlog

from sec_brain.ai.client import AzureAIClient
from sec_brain.exceptions import SecBrainError

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# Similarity threshold — candidates below this score are not linked.
DEFAULT_THRESHOLD: float = 0.60
# Maximum number of related notes to surface.
DEFAULT_TOP_K: int = 3


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class EmbeddingRecord:
    """One entry in the embedding index."""

    stem: str
    title: str
    vector: list[float]

    def to_json_line(self) -> str:
        """Serialise to a single JSONL line."""
        return json.dumps({"stem": self.stem, "title": self.title, "vector": self.vector})

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "EmbeddingRecord":
        """Deserialise from a parsed JSON dict."""
        return cls(
            stem=str(data["stem"]),
            title=str(data["title"]),
            vector=[float(v) for v in data["vector"]],  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------


def _index_path(vault_path: Path) -> Path:
    """Return the path to the JSONL embeddings index file.

    The index lives in a hidden directory *next to* the vault root so it
    is never accidentally committed to a vault sync repo.
    """
    return vault_path.parent / ".sec-brain-index" / "embeddings.jsonl"


def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Return cosine similarities between *query* (1-D) and every row of *matrix*.

    Both inputs are assumed to be L2-normalised, so dot product == cosine sim.
    """
    return matrix @ query  # shape: (n,)


# ---------------------------------------------------------------------------
# EmbeddingStore
# ---------------------------------------------------------------------------


class EmbeddingStore:
    """Manages the local JSONL embedding index for a single vault.

    Args:
        vault_path: Root of the Obsidian vault.
        client: ``AzureAIClient`` instance used to call the embeddings API.
            Defaults to a new instance if not provided.
        threshold: Minimum cosine similarity to consider two notes related.
        top_k: Maximum number of related notes to return.
    """

    def __init__(
        self,
        vault_path: Path,
        client: AzureAIClient | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._vault_path = vault_path
        self._client = client or AzureAIClient()
        self._threshold = threshold
        self._top_k = top_k
        self._index_path = _index_path(vault_path)
        # In-memory cache: list of records + numpy matrix (lazy, invalidated on write)
        self._records: list[EmbeddingRecord] | None = None
        self._matrix: np.ndarray | None = None  # shape: (n, dims)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def add_and_query(
        self,
        stem: str,
        title: str,
        text: str,
    ) -> list[str]:
        """Embed *text*, persist it, and return related note titles.

        This is the main method called from ``VaultWriter``.  It:

        1. Embeds ``title + "\\n\\n" + text`` via the OpenAI API.
        2. Appends the record to the JSONL index.
        3. Returns up to ``top_k`` titles whose cosine similarity exceeds
           ``threshold``, excluding the note itself.

        Args:
            stem: Filename stem of the note being written (e.g.
                ``"my-note-slug"``).
            title: Human-readable note title (stored for display).
            text: Text to embed — typically ``summary + key_points`` joined.

        Returns:
            List of related note titles, most similar first.
        """
        embed_input = f"{title}\n\n{text}"
        vector = await self._client.embed(embed_input)

        record = EmbeddingRecord(stem=stem, title=title, vector=vector)
        self._persist(record)
        # Invalidate in-memory cache so the new record is included next time.
        self._records = None
        self._matrix = None

        related = self._find_similar(stem=stem, vector=vector)
        logger.debug(
            "embedding_store_query_done",
            stem=stem,
            related_count=len(related),
        )
        return related

    def is_indexed(self, stem: str) -> bool:
        """Return True if *stem* already has an entry in the index."""
        records = self._load()
        return any(r.stem == stem for r in records)

    def query(self, stem: str) -> list[str]:
        """Return related note titles for an already-indexed note.

        Looks up the stored vector for *stem* and runs cosine similarity
        against all other records.  Returns up to ``top_k`` titles above
        ``threshold``, excluding the note itself.

        Unlike ``add_and_query``, this makes no API calls — it is safe to
        call on all notes in a batch without incurring embedding costs.

        Args:
            stem: Filename stem of an already-indexed note.

        Returns:
            List of related note titles, most similar first.
            Empty list if *stem* is not in the index.
        """
        records = self._load()
        record = next((r for r in records if r.stem == stem), None)
        if record is None:
            logger.debug("embedding_store_query_stem_not_found", stem=stem)
            return []
        return self._find_similar(stem=stem, vector=record.vector)

    async def backfill(self, stem: str, title: str, text: str) -> None:
        """Add a note to the index without querying for related notes.

        Use this to index notes that were written before embedding support
        was added (e.g. via ``sec-brain vault reindex``).
        """
        if self.is_indexed(stem):
            logger.debug("embedding_store_backfill_skip", stem=stem)
            return
        vector = await self._client.embed(f"{title}\n\n{text}")
        record = EmbeddingRecord(stem=stem, title=title, vector=vector)
        self._persist(record)
        self._records = None
        self._matrix = None
        logger.debug("embedding_store_backfill_done", stem=stem)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _persist(self, record: EmbeddingRecord) -> None:
        """Append *record* to the JSONL file, creating the directory if needed."""
        try:
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            with self._index_path.open("a", encoding="utf-8") as fh:
                fh.write(record.to_json_line() + "\n")
        except OSError as exc:
            raise SecBrainError(
                f"Failed to write embedding index at {self._index_path}: {exc}"
            ) from exc

    def _load(self) -> list[EmbeddingRecord]:
        """Load (and cache) all records from the JSONL file."""
        if self._records is not None:
            return self._records

        records: list[EmbeddingRecord] = []
        if self._index_path.exists():
            for lineno, line in enumerate(
                self._index_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(EmbeddingRecord.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError) as exc:
                    logger.warning(
                        "embedding_store_bad_line",
                        line=lineno,
                        error=str(exc),
                    )

        self._records = records
        logger.debug("embedding_store_loaded", count=len(records))
        return records

    def _get_matrix(self, records: list[EmbeddingRecord]) -> np.ndarray:
        """Return an L2-normalised (n × dims) matrix of all record vectors."""
        if self._matrix is not None:
            return self._matrix

        if not records:
            self._matrix = np.empty((0, 0), dtype=np.float32)
            return self._matrix

        mat = np.array([r.vector for r in records], dtype=np.float32)
        # L2-normalise each row in-place so dot product == cosine similarity.
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
        mat = mat / norms
        self._matrix = mat
        return self._matrix

    def _find_similar(self, stem: str, vector: list[float]) -> list[str]:
        """Return up to ``top_k`` titles most similar to *vector*.

        Excludes the record whose stem matches *stem* (self-link guard).
        """
        records = self._load()
        if not records:
            return []

        matrix = self._get_matrix(records)
        query = np.array(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        similarities = _cosine_similarity(query, matrix)

        # Collect (score, title) pairs, excluding self and below-threshold.
        candidates: list[tuple[float, str]] = []
        for i, record in enumerate(records):
            if record.stem == stem:
                continue
            score = float(similarities[i])
            if score >= self._threshold:
                candidates.append((score, record.title))

        # Sort descending by score, take top_k.
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [title for _, title in candidates[: self._top_k]]
