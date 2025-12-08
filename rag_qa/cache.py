"""Embedding cache to avoid re-computing identical strings."""
import hashlib
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .embedder import Embedder


def _hash(text: str, model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\x00")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


class CachedEmbedder:
    """Wraps an Embedder with a persistent on-disk cache."""

    def __init__(self, embedder: Embedder, cache_dir: Path):
        self.embedder = embedder
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "embeddings.pkl"
        self.cache: Dict[str, np.ndarray] = self._load()

    @property
    def dim(self) -> int:
        return self.embedder.dim

    def _load(self) -> Dict[str, np.ndarray]:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return {}
        return {}

    def _save(self) -> None:
        with open(self.cache_file, "wb") as f:
            pickle.dump(self.cache, f)

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        model_name = type(self.embedder.model).__name__
        keys = [_hash(t, model_name) for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in self.cache]
        if missing_idx:
            missing_texts = [texts[i] for i in missing_idx]
            new_embeddings = self.embedder.encode(missing_texts, batch_size=batch_size)
            for i, emb in zip(missing_idx, new_embeddings):
                self.cache[keys[i]] = emb
            self._save()
        return np.stack([self.cache[k] for k in keys]).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
