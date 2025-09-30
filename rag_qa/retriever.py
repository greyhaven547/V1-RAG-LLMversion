"""Retrieval with optional cross-encoder reranking."""
from typing import List, Optional, Tuple

from sentence_transformers import CrossEncoder

from .chunker import Chunk
from .embedder import Embedder
from .vector_store import FaissVectorStore


class Retriever:
    """Retrieve chunks relevant to a query, optionally reranking with a cross-encoder."""

    def __init__(
        self,
        store: FaissVectorStore,
        embedder: Embedder,
        reranker_model: Optional[str] = None,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker: Optional[CrossEncoder] = (
            CrossEncoder(reranker_model) if reranker_model else None
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        rerank_top_k: int = 20,
    ) -> List[Tuple[Chunk, float]]:
        """Retrieve top_k chunks. If a reranker is set, first fetch rerank_top_k by
        vector similarity, then rerank with the cross-encoder and return top_k.
        """
        query_emb = self.embedder.encode_one(query)

        if self.reranker is None:
            return self.store.search(query_emb, k=top_k)

        # Fetch candidate pool, rerank
        candidates = self.store.search(query_emb, k=rerank_top_k)
        if not candidates:
            return []

        pairs = [[query, c.text] for c, _ in candidates]
        scores = self.reranker.predict(pairs)
        reranked = sorted(
            zip([c for c, _ in candidates], scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(c, float(s)) for c, s in reranked[:top_k]]
