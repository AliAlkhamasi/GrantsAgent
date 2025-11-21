from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from app.api.chat import router as chat_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("⚡ Startar upp GrantsBot...")
    print("✅ PostgreSQL pgvector: Vector search")
    print("✅ Redis: Chat history cache")
    print("✅ OpenAI: Embeddings + LLM")
    
    yield
    
    print("👋 Stänger ner GrantsBot...")

app = FastAPI(
    title="GrantsBot API",
    description="RAG-baserad chatbot för forskningsfinansiering",
    version="2.0.0",
    lifespan=lifespan
)

# CORS (för frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return JSONResponse(
        content={
            "message": "✅ GrantsBot API körs",
            "version": "2.0.0",
            "endpoints": {
                "chat": "POST /api/chat/stream",
                "docs": "/docs"
            }
        },
        media_type="application/json; charset=utf-8",
    )

@app.get("/health")
def health():
    return {"status": "healthy"}

app.include_router(chat_router, prefix="/api/chat", tags=["chat"])