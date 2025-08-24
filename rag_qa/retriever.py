"""Basic retrieval."""
from typing import List, Tuple

from .chunker import Chunk
from .embedder import Embedder
from .vector_store import FaissVectorStore


class Retriever:
    """Retrieve chunks relevant to a query."""

    def __init__(self, store: FaissVectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        query_emb = self.embedder.encode_one(query)
        return self.store.search(query_emb, k=top_k)
