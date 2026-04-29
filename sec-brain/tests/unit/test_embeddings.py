"""Unit tests for vault/embeddings.py — EmbeddingStore and cosine similarity."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from sec_brain.vault.embeddings import (
    DEFAULT_THRESHOLD,
    DEFAULT_TOP_K,
    EmbeddingRecord,
    EmbeddingStore,
    _cosine_similarity,
    _index_path,
)

# All test vectors use this fixed dimensionality to keep numpy happy.
DIMS = 16


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _vault(tmp_path: Path) -> Path:
    """Create and return a unique vault subdirectory for each test."""
    vault = tmp_path / "vault"
    vault.mkdir()
    return vault


def _make_store(
    vault_path: Path,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[EmbeddingStore, AsyncMock]:
    """Return an EmbeddingStore wired to a mock AzureAIClient."""
    mock_client = MagicMock()
    mock_client.embed = AsyncMock(return_value=[0.1] * DIMS)
    store = EmbeddingStore(
        vault_path=vault_path,
        client=mock_client,
        threshold=threshold,
        top_k=top_k,
    )
    return store, mock_client


def _unit_vector(seed: int, dims: int = DIMS) -> list[float]:
    """Return a reproducible L2-normalised vector of length *dims*."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dims).astype(np.float32)
    v = v / np.linalg.norm(v)
    return v.tolist()


def _rec(stem: str, seed: int) -> EmbeddingRecord:
    return EmbeddingRecord(stem=stem, title=stem.replace("-", " ").title(), vector=_unit_vector(seed))


# ---------------------------------------------------------------------------
# EmbeddingRecord
# ---------------------------------------------------------------------------


def test_embedding_record_round_trips_json() -> None:
    rec = EmbeddingRecord(stem="my-note", title="My Note", vector=[0.1, 0.2, 0.3])
    line = rec.to_json_line()
    data = json.loads(line)
    restored = EmbeddingRecord.from_dict(data)
    assert restored.stem == rec.stem
    assert restored.title == rec.title
    assert restored.vector == pytest.approx(rec.vector)


# ---------------------------------------------------------------------------
# _index_path
# ---------------------------------------------------------------------------


def test_index_path_is_sibling_of_vault(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    path = _index_path(vault)
    assert path.parent.parent == tmp_path
    assert path.name == "embeddings.jsonl"


# ---------------------------------------------------------------------------
# _cosine_similarity
# ---------------------------------------------------------------------------


def test_cosine_similarity_identical_vectors() -> None:
    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mat = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    scores = _cosine_similarity(v, mat)
    assert scores[0] == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors() -> None:
    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mat = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    scores = _cosine_similarity(v, mat)
    assert scores[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# EmbeddingStore._persist and _load
# ---------------------------------------------------------------------------


def test_store_persist_creates_jsonl_file(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path))
    rec = EmbeddingRecord(stem="a", title="A", vector=_unit_vector(0))
    store._persist(rec)

    idx = _index_path(store._vault_path)
    assert idx.exists()
    lines = [l for l in idx.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["stem"] == "a"


def test_store_load_reads_all_records(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path))
    for i in range(3):
        store._persist(_rec(f"note-{i}", seed=i))

    records = store._load()
    assert len(records) == 3
    assert records[0].stem == "note-0"


def test_store_load_skips_corrupt_lines(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    idx = _index_path(vault)
    idx.parent.mkdir(parents=True, exist_ok=True)
    good = EmbeddingRecord(stem="ok", title="OK", vector=_unit_vector(1)).to_json_line()
    idx.write_text(good + "\nNOT JSON\n")

    store, _ = _make_store(vault)
    records = store._load()
    assert len(records) == 1
    assert records[0].stem == "ok"


def test_store_load_returns_empty_when_no_file(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path))
    assert store._load() == []


# ---------------------------------------------------------------------------
# EmbeddingStore.is_indexed
# ---------------------------------------------------------------------------


def test_is_indexed_true_for_existing_stem(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path))
    store._persist(_rec("exists", seed=0))
    assert store.is_indexed("exists") is True


def test_is_indexed_false_for_missing_stem(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path))
    assert store.is_indexed("ghost") is False


# ---------------------------------------------------------------------------
# EmbeddingStore._find_similar
# ---------------------------------------------------------------------------


def test_find_similar_returns_above_threshold(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path), threshold=0.5, top_k=5)
    v = _unit_vector(seed=0)

    # Two identical vectors → cosine sim = 1.0 (above threshold).
    store._persist(EmbeddingRecord(stem="note-b", title="Note B", vector=v))
    # An orthogonal-ish vector → lower sim.
    store._persist(EmbeddingRecord(stem="note-c", title="Note C", vector=_unit_vector(seed=99)))
    store._records = None

    related = store._find_similar(stem="query", vector=v)
    assert "Note B" in related


def test_find_similar_excludes_self(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path), threshold=0.0, top_k=5)
    v = _unit_vector(seed=42)
    store._persist(EmbeddingRecord(stem="self", title="Self Note", vector=v))
    store._persist(EmbeddingRecord(stem="other", title="Other Note", vector=v))
    store._records = None

    related = store._find_similar(stem="self", vector=v)
    assert "Self Note" not in related
    assert "Other Note" in related


def test_find_similar_respects_top_k(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path), threshold=0.0, top_k=2)
    v = _unit_vector(seed=1)
    for i in range(5):
        store._persist(EmbeddingRecord(stem=f"note-{i}", title=f"Note {i}", vector=v))
    store._records = None

    related = store._find_similar(stem="query", vector=v)
    assert len(related) <= 2


def test_find_similar_returns_empty_when_index_empty(tmp_path: Path) -> None:
    store, _ = _make_store(_vault(tmp_path))
    assert store._find_similar(stem="x", vector=_unit_vector(0)) == []


# ---------------------------------------------------------------------------
# EmbeddingStore.query (sync, no API call)
# ---------------------------------------------------------------------------


def test_query_returns_related_for_indexed_stem(tmp_path: Path) -> None:
    """query() must return similar titles for an already-indexed note."""
    store, _ = _make_store(_vault(tmp_path), threshold=0.5, top_k=3)
    v = _unit_vector(seed=7)
    store._persist(EmbeddingRecord(stem="note-a", title="Note A", vector=v))
    store._persist(EmbeddingRecord(stem="note-b", title="Note B", vector=v))
    store._records = None

    related = store.query(stem="note-a")
    assert "Note B" in related
    assert "Note A" not in related  # no self-link


def test_query_returns_empty_for_unindexed_stem(tmp_path: Path) -> None:
    """query() must return [] when the stem is not in the index."""
    store, _ = _make_store(_vault(tmp_path))
    assert store.query(stem="ghost") == []


def test_query_makes_no_api_calls(tmp_path: Path) -> None:
    """query() must never call the embedding API."""
    store, mock_client = _make_store(_vault(tmp_path), threshold=0.0, top_k=3)
    v = _unit_vector(seed=3)
    store._persist(EmbeddingRecord(stem="note-a", title="Note A", vector=v))
    store._records = None

    store.query(stem="note-a")
    mock_client.embed.assert_not_called()


# ---------------------------------------------------------------------------
# EmbeddingStore.add_and_query (async)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_add_and_query_calls_embed_and_persists(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    store, mock_client = _make_store(vault)
    mock_client.embed = AsyncMock(return_value=_unit_vector(seed=5))

    related = await store.add_and_query(
        stem="new-note", title="New Note", text="Some content"
    )

    mock_client.embed.assert_awaited_once()
    assert store.is_indexed("new-note")
    assert isinstance(related, list)


@pytest.mark.asyncio()
async def test_add_and_query_returns_similar_notes(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    store, mock_client = _make_store(vault, threshold=0.5, top_k=3)

    # Pre-populate index with a note using the same vector.
    v_similar = _unit_vector(seed=7)
    store._persist(EmbeddingRecord(stem="similar-note", title="Similar Note", vector=v_similar))
    store._records = None

    mock_client.embed = AsyncMock(return_value=v_similar)
    related = await store.add_and_query(stem="new-note", title="New Note", text="text")
    assert "Similar Note" in related


# ---------------------------------------------------------------------------
# EmbeddingStore.backfill (async)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_backfill_adds_unindexed_note(tmp_path: Path) -> None:
    store, mock_client = _make_store(_vault(tmp_path))
    mock_client.embed = AsyncMock(return_value=_unit_vector(seed=0))

    await store.backfill(stem="old-note", title="Old Note", text="content")

    assert store.is_indexed("old-note")
    mock_client.embed.assert_awaited_once()


@pytest.mark.asyncio()
async def test_backfill_skips_already_indexed_note(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    store, mock_client = _make_store(vault)
    store._persist(_rec("existing", seed=0))
    store._records = None

    mock_client.embed = AsyncMock(return_value=_unit_vector(seed=0))
    await store.backfill(stem="existing", title="Existing", text="content")

    mock_client.embed.assert_not_awaited()


# ---------------------------------------------------------------------------
# NoteLinker.process — related_titles parameter
# ---------------------------------------------------------------------------


def test_linker_process_adds_related_section() -> None:
    from sec_brain.vault.linker import NoteLinker

    md = "---\nsource: web\n---\n\n# My Note\n\n## Summary\nSome content.\n"
    linker = NoteLinker(vault_path=None)
    result = linker.process(
        md,
        tags=[],
        related_titles=["AI Agents Overview", "Robotics Weekly"],
    )
    assert "## Related" in result
    assert "[[AI Agents Overview]]" in result
    assert "[[Robotics Weekly]]" in result


def test_linker_process_deduplicates_related_and_links(tmp_path: Path) -> None:
    """A title already injected as an exact wiki-link must not appear in Related."""
    from sec_brain.vault.linker import NoteLinker

    vault = _vault(tmp_path)
    (vault / "python-basics.md").write_text("# Python Basics\n\nContent.")
    md = (
        "---\nsource: web\n---\n\n# My Note\n\n## Summary\n"
        "Python Basics are important.\n"
    )
    linker = NoteLinker(vault_path=vault)
    result = linker.process(
        md,
        tags=[],
        current_stem="my-note",
        related_titles=["Python Basics"],  # same title as exact match
    )
    # Should appear as [[Python Basics]] in Links, not duplicated in Related.
    assert result.count("[[Python Basics]]") >= 1
    assert "## Related" not in result
