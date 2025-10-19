"""Answer generation given retrieved context."""
from typing import Iterator, List, Tuple

from .chunker import Chunk
from .config import GenerationConfig
from .llm import LLMClient


def format_context(chunks: List[Tuple[Chunk, float]]) -> str:
    """Format retrieved chunks into a context block for the prompt."""
    parts = []
    for i, (chunk, score) in enumerate(chunks, start=1):
        parts.append(f"[Source {i}: {chunk.source}]\n{chunk.text}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: List[Tuple[Chunk, float]],
                   system_prompt: str) -> List[dict]:
    context = format_context(chunks)
    user_msg = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above. Cite sources as [Source N]."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]


def generate_answer(
    question: str,
    chunks: List[Tuple[Chunk, float]],
    llm: LLMClient,
    config: GenerationConfig,
) -> str:
    messages = build_messages(question, chunks, config.system_prompt)
    return llm.complete(messages, temperature=config.temperature,
                        max_tokens=config.max_tokens)


def stream_answer(
    question: str,
    chunks: List[Tuple[Chunk, float]],
    llm: LLMClient,
    config: GenerationConfig,
) -> Iterator[str]:
    messages = build_messages(question, chunks, config.system_prompt)
    return llm.stream(messages, temperature=config.temperature,
                      max_tokens=config.max_tokens)
