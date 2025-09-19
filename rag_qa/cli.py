"""Command-line interface for ingest + query."""
import argparse
from pathlib import Path

from .config import load_config
from .embedder import Embedder
from .ingest import ingest_path
from .llm import LLMClient
from .pipeline import RAGPipeline
from .vector_store import FaissVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="RAG document Q&A.")
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="Ingest documents into an index.")
    ing.add_argument("path", type=Path, help="File or directory to ingest.")
    ing.add_argument("--index", type=Path, default=Path("indexes/default"))
    ing.add_argument("--config", type=Path, default=None)

    q = sub.add_parser("query", help="Ask a question against an index.")
    q.add_argument("question", help="The question to answer.")
    q.add_argument("--index", type=Path, default=Path("indexes/default"))
    q.add_argument("--config", type=Path, default=None)

    return parser


def main():
    args = build_parser().parse_args()
    config = load_config(args.config) if args.config else load_config()

    if args.command == "ingest":
        embedder = Embedder(
            model_name=config.embedding.model_name,
            device=config.embedding.device,
            normalize=config.embedding.normalize,
        )
        store = ingest_path(args.path, config, embedder)
        store.save(args.index)
        print(f"Indexed {len(store)} chunks into {args.index}")

    elif args.command == "query":
        store = FaissVectorStore.load(args.index)
        llm = LLMClient(model=config.generation.model)
        pipeline = RAGPipeline(store, config, llm)
        response = pipeline.query(args.question)
        print(response.answer)
        print("\nSources:")
        for i, (chunk, score) in enumerate(response.sources, 1):
            print(f"  [{i}] {chunk.source} (score={score:.3f})")


if __name__ == "__main__":
    main()
