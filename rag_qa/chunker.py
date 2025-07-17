"""Text chunking with overlap."""
from dataclasses import dataclass
from typing import List

import tiktoken

from .loader import Document


@dataclass
class Chunk:
    """A chunk of text with its source document and position."""
    text: str
    source: str
    chunk_index: int
    metadata: dict


class TokenChunker:
    """Chunk text by token count with configurable overlap."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64,
                 encoding_name: str = "cl100k_base"):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def chunk_text(self, text: str) -> List[str]:
        tokens = self.encoding.encode(text)
        chunks: List[str] = []
        start = 0
        step = self.chunk_size - self.chunk_overlap
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunks.append(self.encoding.decode(chunk_tokens))
            if end == len(tokens):
                break
            start += step
        return chunks

    def chunk_document(self, doc: Document) -> List[Chunk]:
        texts = self.chunk_text(doc.text)
        return [
            Chunk(
                text=t,
                source=doc.source,
                chunk_index=i,
                metadata=dict(doc.metadata),
            )
            for i, t in enumerate(texts)
        ]
