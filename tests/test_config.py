"""Tests for config loading."""
from pathlib import Path

import yaml

from rag_qa.config import load_config


def test_default_config():
    cfg = load_config()
    assert cfg.chunking.chunk_size == 512
    assert cfg.retrieval.top_k == 5


def test_yaml_override(tmp_path: Path):
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "chunking": {"chunk_size": 256},
        "retrieval": {"top_k": 10, "use_reranker": False},
    }))
    cfg = load_config(cfg_file)
    assert cfg.chunking.chunk_size == 256
    assert cfg.retrieval.top_k == 10
    assert cfg.retrieval.use_reranker is False
    # Untouched fields keep defaults
    assert cfg.chunking.chunk_overlap == 64
