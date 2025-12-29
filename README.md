# RAG VERSION1- Document

A retrieval-augmented generation system for question answering over local documents.
Built on sentence-transformers, FAISS, and OpenAI-compatible LLMs.

## Installation

```bash
pip install -e .
```

Set your LLM API key:

```bash
export OPENAI_API_KEY=...
```

## Quickstart

Ingest a directory of documents:

```bash
rag ingest ./docs --index indexes/mydocs
```

Ask a question:

```bash
rag query "What does the report say about Q3 revenue?" --index indexes/mydocs
```

Run the HTTP server:

```bash
uvicorn rag_qa.server:app --host 0.0.0.0 --port 8000
```

Then:

```bash
curl -X POST http://localhost:8000/query \\
  -H 'Content-Type: application/json' \\
  -d '{"question": "What is the main topic?"}'
```

## Configuration

Create a `config.yaml`:

```yaml
chunking:
  chunk_size: 512
  chunk_overlap: 64
retrieval:
  top_k: 5
  use_reranker: true
generation:
  model: gpt-4o-mini
  temperature: 0.1
```

Pass with `--config config.yaml`.

## Architecture

```
rag_qa/
  config.py        # dataclass-based config + YAML loader
  loader.py        # document loading (txt, md, pdf)
  chunker.py       # token-aware chunking
  embedder.py      # sentence-transformers wrapper
  cache.py         # persistent embedding cache
  vector_store.py  # FAISS index + chunk metadata
  ingest.py        # load + chunk + embed + index
  retriever.py     # vector search + cross-encoder reranking
  llm.py           # OpenAI-compatible LLM client
  generator.py     # prompt construction + answer generation
  pipeline.py      # end-to-end RAG pipeline
  cli.py           # command-line interface
  server.py        # FastAPI app
tests/
  test_chunker.py
  test_vector_store.py
  test_config.py
```

## Running tests

```bash
pip install -e '.[dev]'
pytest tests/
```

## License

MIT
