from fastapi import FastAPI

from app.api.documents import router as document_router
from app.api.chat import router as chat_router

app = FastAPI(
    title="Enterprise Agentic RAG",
    version="1.0.0",
)

app.include_router(
    document_router,
    prefix="/api",
    tags=["Documents"],
)

app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"],
)

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "application": "Enterprise Agentic RAG",
    }