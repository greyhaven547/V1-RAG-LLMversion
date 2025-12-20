"""Tests for FaissVectorStore."""
from pathlib import Path

import numpy as np
import pytest

from rag_qa.chunker import Chunk
from rag_qa.vector_store import FaissVectorStore


def make_chunks(n: int):
    return [
        Chunk(text=f"chunk {i}", source=f"doc{i}.txt", chunk_index=i, metadata={})
        for i in range(n)
    ]


def test_add_and_search():
    store = FaissVectorStore(dim=4)
    embeddings = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ], dtype=np.float32)
    store.add(embeddings, make_chunks(3))

    query = np.array([1, 0, 0, 0], dtype=np.float32)
    results = store.search(query, k=2)
    assert len(results) == 2
    # First result should be the matching vector
    assert results[0][0].chunk_index == 0


def test_dim_mismatch_raises():
    store = FaissVectorStore(dim=4)
    embeddings = np.ones((1, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        store.add(embeddings, make_chunks(1))


def test_save_and_load(tmp_path: Path):
    store = FaissVectorStore(dim=4)
    embeddings = np.eye(3, 4, dtype=np.float32)
    store.add(embeddings, make_chunks(3))
    store.save(tmp_path / "idx")

    loaded = FaissVectorStore.load(tmp_path / "idx")
    assert len(loaded) == 3
    assert loaded.dim == 4
