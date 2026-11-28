"""
FastAPI Backend for the RAG vs. MeMo Split-Screen Web App
---------------------------------------------------------
Reuses the exact BM25 RAG + MeMo 3-Stage logic from `rag_vs_memo.py`
and `live_memo.py`. Reads API keys safely from environment variables
(or an optional per-request header kept only in memory).
"""

import os
from functools import lru_cache
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from live_memo import call_gemini, call_groq, get_groq_models
from rag_vs_memo import (
    ARCHIVE_DOCS,
    PDF_DIGEST_PATH,
    PDF_TEXT_PATH,
    load_pdf_chunks,
    run_memo_structured,
    run_rag,
)

app = FastAPI(title="RAG vs. MeMo Arena API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _cached_pdf_data() -> tuple[list[dict], str]:
    chunks = load_pdf_chunks()
    with open(PDF_DIGEST_PATH, "r", encoding="utf-8") as f:
        digest = f.read()
    return chunks, digest


@lru_cache(maxsize=4)
def _cached_groq_models(api_key: str) -> tuple[str, str]:
    return get_groq_models(api_key)


def _get_corpus(corpus: Literal["searle", "archive"]) -> tuple[list[dict], str]:
    if corpus == "searle" and os.path.exists(PDF_TEXT_PATH) and os.path.exists(PDF_DIGEST_PATH):
        return _cached_pdf_data()
    memo_text = "\n".join(f"- {d['text']}" for d in ARCHIVE_DOCS)
    return ARCHIVE_DOCS, memo_text


def _build_clients(header_key: Optional[str], same_model: bool = False):
    key = (header_key or "").strip()
    groq_env = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_env = os.environ.get("GEMINI_API_KEY", "").strip()

    if key.startswith("gsk_") or (not key and groq_env):
        active_key = key or groq_env
        exec_model, mem_model = _cached_groq_models(active_key)
        chosen_mem = exec_model if same_model else mem_model
        ask_exec = lambda p, s="", mt=500: call_groq(p, active_key, exec_model, s, mt)
        ask_mem = lambda p, s="", mt=160: call_groq(
            p, active_key, chosen_mem, s, max(mt, 300) if same_model else mt
        )
        return ask_exec, ask_mem, exec_model, chosen_mem

    if key or gemini_env:
        active_key = key or gemini_env
        ask_exec = lambda p, s="", mt=500: call_gemini(p, active_key, s)
        return ask_exec, ask_exec, "gemini-3.8-flash", "gemini-3.8-flash"

    raise HTTPException(
        status_code=400,
        detail="No API key found. Set $env:GROQ_API_KEY in PowerShell or enter a session key in the UI.",
    )


class QueryRequest(BaseModel):
    question: str
    corpus: Literal["searle", "archive"] = "searle"
    knowledge_mode: Literal["strict", "hybrid"] = "strict"
    same_model: bool = False


@app.get("/api/status")
def get_status(x_api_key: Optional[str] = Header(default=None)):
    groq_env = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_env = os.environ.get("GEMINI_API_KEY", "").strip()
    pdf_ready = os.path.exists(PDF_TEXT_PATH) and os.path.exists(PDF_DIGEST_PATH)

    models = {"executive": "Not configured", "memory": "Not configured"}
    has_key = bool(x_api_key or groq_env or gemini_env)
    if groq_env or (x_api_key and x_api_key.startswith("gsk_")):
        exec_m, mem_m = _cached_groq_models(x_api_key or groq_env)
        models = {"executive": exec_m, "memory": mem_m}
    elif gemini_env or x_api_key:
        models = {"executive": "gemini-3.8-flash", "memory": "gemini-3.8-flash"}

    pdf_chunks_count = len(_cached_pdf_data()[0]) if pdf_ready else 0
    return {
        "has_server_key": bool(groq_env or gemini_env),
        "has_key": has_key,
        "models": models,
        "corpora": [
            {
                "id": "searle",
                "name": "Searle (1980) 42-Page Paper",
                "detail": f"{pdf_chunks_count} chunks",
                "available": pdf_ready,
            },
            {
                "id": "archive",
                "name": "16-Doc Borealis Archive",
                "detail": f"{len(ARCHIVE_DOCS)} docs",
                "available": True,
            },
        ],
    }


@app.post("/api/rag")
def api_rag(req: QueryRequest, x_api_key: Optional[str] = Header(default=None)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    ask_exec, _, exec_model, _ = _build_clients(x_api_key)
    docs, _ = _get_corpus(req.corpus)
    allow_general = req.knowledge_mode == "hybrid"

    try:
        answer, elapsed, hits = run_rag(req.question, docs, ask_exec, allow_general=allow_general)
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    return {
        "model": exec_model,
        "answer": answer,
        "elapsed_ms": round(elapsed * 1000),
        "used_general_knowledge": "[general knowledge]" in answer.lower(),
        "retrieved_chunks": [
            {"id": doc["id"], "score": round(score, 2), "text": doc["text"]}
            for doc, score in hits
        ],
    }


@app.post("/api/memo")
def api_memo(req: QueryRequest, x_api_key: Optional[str] = Header(default=None)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    ask_exec, ask_mem, exec_model, mem_model = _build_clients(x_api_key, same_model=req.same_model)
    _, memo_knowledge = _get_corpus(req.corpus)
    allow_general = req.knowledge_mode == "hybrid"

    try:
        res = run_memo_structured(
            req.question, memo_knowledge, ask_exec, ask_mem, allow_general=allow_general
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    return {
        "executive_model": exec_model,
        "memory_model": mem_model,
        "answer": res["answer"],
        "elapsed_ms": round(res["elapsed"] * 1000),
        "sub_questions": res["sub_questions"],
        "turns": res["turns"],
        "dead_ends": res["dead_ends"],
        "justification": res["justification"],
        "used_general_knowledge": res["used_general_knowledge"],
    }
