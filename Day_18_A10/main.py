
import sys
import os
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Depends,
    Request,
)
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("API_KEY")

if not API_KEY:
    raise RuntimeError(
        "API_KEY is missing from Day_18_A10/.env"
    )
GROQ_FALLBACK_MODEL = os.getenv(
    "GROQ_FALLBACK_MODEL",
    "qwen/qwen3.8-27b"
)


# Import existing RAG application
DAY12_RAG_DIR = BASE_DIR.parent
sys.path.insert(0, str(DAY12_RAG_DIR))

from rag_ratelimit import answer as rag_answer


# API key authentication
api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


async def verify_api_key(
    api_key: str = Depends(api_key_header)
):
    if not api_key or api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )

    return api_key


# Rate limiter
limiter = Limiter(
    key_func=get_remote_address
)


# FastAPI application
app = FastAPI(
    title="Day 18 - Secure RAG Chatbot API",
    description="Authenticated and rate-limited RAG chatbot service",
    version="2.1.0"
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)


# Request model
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


# Response model
class AskResponse(BaseModel):
    answer: str
    sources: list[str] = []


# Health endpoint
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "message": "RAG API is running"
    }


# Ask endpoint
@app.post("/ask", response_model=AskResponse)
@limiter.limit("5/minute")
async def ask(
    request: Request,
    body: AskRequest,
    top_k: int = Query(default=4, ge=1, le=10),
    api_key: str = Depends(verify_api_key)
):
    try:
        answer_text = await asyncio.wait_for(
            run_in_threadpool(
                rag_answer,
                body.question,
                top_k
            ),
            timeout=30
        )

        return AskResponse(
            answer=answer_text,
            sources=[]
        )

    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="The request timed out. Please try again later."
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="The RAG service is temporarily unavailable."
        )
