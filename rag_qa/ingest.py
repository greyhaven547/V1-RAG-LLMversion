"""Ingestion pipeline: load -> chunk -> embed -> store."""
from pathlib import Path
from typing import List

from .config import Config
from .loader import load_directory, load_document, Document
from .chunker import TokenChunker, Chunk
from .embedder import Embedder
from .vector_store import FaissVectorStore


def ingest_documents(
    documents: List[Document],
    config: Config,
    embedder: Embedder,
) -> FaissVectorStore:
    """Chunk, embed, and index a list of documents."""
    chunker = TokenChunker(
        chunk_size=config.chunking.chunk_size,
        chunk_overlap=config.chunking.chunk_overlap,
    )

    all_chunks: List[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunker.chunk_document(doc))

    if not all_chunks:
        raise ValueError("No chunks produced — check your inputs.")

    texts = [c.text for c in all_chunks]
    embeddings = embedder.encode(texts, batch_size=config.embedding.batch_size)

    store = FaissVectorStore(dim=embedder.dim)
    store.add(embeddings, all_chunks)
    return store


def ingest_path(path: Path, config: Config, embedder: Embedder) -> FaissVectorStore:
    """Ingest either a single file or a directory."""
    if path.is_dir():
        docs = load_directory(path)
    else:
        docs = [load_document(path)]
    if not docs:
        raise ValueError(f"No documents found at {path}")
    return ingest_documents(docs, config, embedder)
