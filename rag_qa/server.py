"""FastAPI server exposing the RAG pipeline over HTTP."""
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .config import load_config
from .llm import LLMClient
from .pipeline import RAGPipeline
from .vector_store import FaissVectorStore


class QueryRequest(BaseModel):
    question: str
    stream: bool = False


class SourceInfo(BaseModel):
    source: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]


def create_app(index_dir: Path = Path("indexes/default"), config_path: Path = None) -> FastAPI:
    config = load_config(config_path) if config_path else load_config()
    store = FaissVectorStore.load(index_dir)
    llm = LLMClient(model=config.generation.model)
    pipeline = RAGPipeline(store, config, llm)

    app = FastAPI(title="RAG Doc Q&A")

    @app.get("/health")
    def health():
        return {"status": "ok", "n_chunks": len(store)}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest):
        if req.stream:
            raise HTTPException(400, "Use /query/stream for streaming.")
        resp = pipeline.query(req.question)
        return QueryResponse(
            answer=resp.answer,
            sources=[
                SourceInfo(source=c.source, score=s, text=c.text)
                for c, s in resp.sources
            ],
        )

    @app.post("/query/stream")
    def query_stream(req: QueryRequest):
        token_stream, _ = pipeline.query_stream(req.question)

        def gen():
            for token in token_stream:
                yield token

        return StreamingResponse(gen(), media_type="text/plain")

    return app


# app instance created lazily by uvicorn factory
