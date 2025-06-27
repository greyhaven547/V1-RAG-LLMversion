"""Configuration management."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 32
    normalize: bool = True


@dataclass
class ChunkingConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    separator: str = "\n\n"


@dataclass
class RetrievalConfig:
    top_k: int = 5
    rerank_top_k: int = 20
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class GenerationConfig:
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 512
    system_prompt: str = (
        "You are a helpful assistant. Answer the user's question based only on "
        "the provided context. If the context does not contain the answer, say so."
    )


@dataclass
class Config:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    index_dir: Path = Path("./indexes")
    cache_dir: Path = Path("./.cache")


def load_config(path: Optional[Path] = None) -> Config:
    """Load config from YAML file, or return defaults."""
    if path is None or not path.exists():
        return Config()
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    cfg = Config()
    for section, values in data.items():
        if hasattr(cfg, section) and isinstance(values, dict):
            sub = getattr(cfg, section)
            for k, v in values.items():
                if hasattr(sub, k):
                    setattr(sub, k, v)
    return cfg
