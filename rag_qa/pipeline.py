"""End-to-end RAG pipeline."""
from dataclasses import dataclass
from typing import Iterator, List, Tuple

from .chunker import Chunk
from .config import Config
from .embedder import Embedder
from .generator import generate_answer, stream_answer
from .llm import LLMClient
from .retriever import Retriever
from .vector_store import FaissVectorStore


@dataclass
class RAGResponse:
    answer: str
    sources: List[Tuple[Chunk, float]]


class RAGPipeline:
    """Compose retrieval + generation."""

    def __init__(self, store: FaissVectorStore, config: Config, llm: LLMClient):
        self.config = config
        self.embedder = Embedder(
            model_name=config.embedding.model_name,
            device=config.embedding.device,
            normalize=config.embedding.normalize,
        )
        reranker = (config.retrieval.reranker_model
                    if config.retrieval.use_reranker else None)
        self.retriever = Retriever(store, self.embedder, reranker_model=reranker)
        self.llm = llm

    def query(self, question: str) -> RAGResponse:
        sources = self.retriever.retrieve(
            question,
            top_k=self.config.retrieval.top_k,
            rerank_top_k=self.config.retrieval.rerank_top_k,
        )
        answer = generate_answer(question, sources, self.llm, self.config.generation)
        return RAGResponse(answer=answer, sources=sources)

    def query_stream(self, question: str) -> Tuple[Iterator[str], List[Tuple[Chunk, float]]]:
        sources = self.retriever.retrieve(
            question,
            top_k=self.config.retrieval.top_k,
            rerank_top_k=self.config.retrieval.rerank_top_k,
        )
        token_stream = stream_answer(question, sources, self.llm, self.config.generation)
        return token_stream, sources
