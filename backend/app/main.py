from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from contextlib import asynccontextmanager
import json, os, pickle
import faiss
from langdetect import detect
import re  # ← NYTT
import numpy as np
from app.api.chat import router as chat_router

from app.rag.embeddings import get_model, embed
from app.rag.vectorstore import VectorStore
from app.rag.llm import gpt4o_generate_stream  # GPT-4o-mini streaming
from app.rag.prompt import build_prompt
from app.rag.utils import detect_question_style
from app.ingestion.crawler import crawl_and_index
from app.ingestion.kallor import ALL_URLS  # ✅ Importera alla källor från kallor.py
from app.rag.semantic_intent import detect_intent_semantic


# ========= Intent-hints (styr svaret i prompten) =========
INTENT_HINTS = {
    "application_process": "\n\nFokusera på en komplett, klickbar steg-för-steg-guide från rätt källa.",
    "consortium_requirements": "\n\nFokusera på krav för konsortier: minsta parter, roller, SME/storföretag, medfinansiering, vanliga fallgropar.",
    "find_calls_for_idea": "\n\nLista 3-6 relevanta utlysningar med titel, 1-2 rader motivering och klickbar länk.",
    "eligibility": "\n\nFokusera på vem som får söka: typer av organisationer, behörighet, ev. begränsningar.",
    "reporting": "\n\nFokusera på rapporteringsflödet: var, när, vilka dokument, och klickbar länk till mall/portal.",
}
# =========================================================


# ========================
# 📂 SÖKVÄGAR
# ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # /backend/app
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "data"))  # -> /backend/data
INDEX_PATH = os.path.join(DATA_DIR, "faiss.index")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.pkl")

os.makedirs(DATA_DIR, exist_ok=True)


# ========================
# 🌟 Lifespan (start/stop)
# ========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Körs när appen startar och stänger ner.
    Laddar modellen och index eller bygger nytt om det saknas.
    """
    global model, store
    print("⚡ Startar upp GrantsBot...")

    model = get_model()

    if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        print("✅ Laddar tidigare index...")
        faiss_index = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        store = VectorStore(faiss_index, chunks)
        print(f"✅ Laddat index med {len(chunks)} chunks")
    else:
        print("⚡ Inget index hittades — skapar nytt...")
        index, chunks = crawl_and_index(ALL_URLS, model)
        if index:
            faiss.write_index(index, INDEX_PATH)
            with open(CHUNKS_PATH, "wb") as f:
                pickle.dump(chunks, f)
            store = VectorStore(index, chunks)
            print(f"✅ Nytt index skapat med {len(chunks)} chunks")
        else:
            print("❌ Ingen data kunde indexeras.")
            
    from app.api import chat
    chat.store = store
    chat.model = model

    yield  # <--- här körs själva appen

    print("👋 Stänger ner GrantsBot...")


# ========================
# 🚀 FastAPI
# ========================
app = FastAPI(title="GrantsBot API", lifespan=lifespan)

model = None
store = None


@app.get("/")
def root():
    return JSONResponse(
        content={"message": "✅ GrantsBot API körs. Använd POST /chat/stream för att chatta."},
        media_type="application/json; charset=utf-8"
    )

app.include_router(chat_router, prefix="/chat")  # separerad router i api/chat.py