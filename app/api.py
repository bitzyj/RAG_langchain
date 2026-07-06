"""FastAPI 接口。"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import load_settings
from app.rag_chain import LangChainRAGPipeline


app = FastAPI(title="LangChain RAG Demo")
pipeline = LangChainRAGPipeline(load_settings())


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/index/status")
def index_status() -> dict:
    return pipeline.get_index_status()


@app.post("/index")
def index_documents() -> dict:
    try:
        chunk_count = pipeline.index_documents()
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return {"chunk_count": chunk_count}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空。")

    try:
        answer, citations = pipeline.answer(request.question)
    except FileNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return {
        "question": request.question,
        "answer": answer,
        "citations": [
            {
                "chunk_id": document.metadata.get("chunk_id"),
                "source_file": document.metadata.get("source_file"),
                "content": document.page_content,
            }
            for document in citations
        ],
    }
