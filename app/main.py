import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import DEV_TENANT_ID, DEV_USER_ID
from app.orchestrator import rag_chat

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise RAG API",
    version="1.0.0",
    description="API for chatting with uploaded enterprise PDF documents.",
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = None


class Source(BaseModel):
    document_name: str
    page_number: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str | None
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = rag_chat(
            question=request.question,
            tenant_id=DEV_TENANT_ID,
            user_id=DEV_USER_ID,
            conversation_id=request.conversation_id,
        )
        return result

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception:
        logger.exception("Chat API request failed")
        raise HTTPException(
            status_code=500,
            detail="The chat request could not be completed.",
        )