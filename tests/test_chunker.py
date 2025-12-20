"""Tests for TokenChunker."""
import pytest

from rag_qa.chunker import TokenChunker
from rag_qa.loader import Document


def test_chunk_text_basic():
    chunker = TokenChunker(chunk_size=10, chunk_overlap=2)
    text = "hello world " * 50
    chunks = chunker.chunk_text(text)
    assert len(chunks) > 1
    for c in chunks:
        assert isinstance(c, str)
        assert len(c) > 0


def test_chunk_text_short():
    chunker = TokenChunker(chunk_size=1000, chunk_overlap=100)
    chunks = chunker.chunk_text("short text")
    assert len(chunks) == 1


def test_chunk_overlap_validation():
    with pytest.raises(ValueError):
        TokenChunker(chunk_size=10, chunk_overlap=10)


def test_chunk_document():
    chunker = TokenChunker(chunk_size=20, chunk_overlap=5)
    doc = Document(
        text="word " * 100,
        source="test.txt",
        metadata={"type": "txt"},
    )
    chunks = chunker.chunk_document(doc)
    assert all(c.source == "test.txt" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
