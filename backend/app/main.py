from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from contextlib import asynccontextmanager
import json, os, pickle
import faiss
from langdetect import detect
import re  # ← NYTT

from app.rag.embeddings import get_model, embed
from app.rag.vectorstore import VectorStore
from app.rag.llm import gpt4o_generate_stream  # GPT-4o-mini streaming
from app.rag.prompt import build_prompt
from app.rag.utils import detect_question_style
from app.ingestion.crawler import crawl_and_index
from app.ingestion.kallor import ALL_URLS  # ✅ Importera alla källor från kallor.py

# ========= Domän-hints (frågeord → domän) =========
AGENCY_HINTS = [
    (r"\bmsb\b|myndigheten för samhällsskydd", "msb.se"),
    (r"\benergimyndigheten\b", "energimyndigheten.se"),
    (r"\benergiforsk\b", "energiforsk.se"),
    (r"\b(infra\s?sweden|infrasweden)\b", "infrasweden.nu"),
    (r"\bssf\b|strategiska forsk", "strategiska.se"),
    (r"\bvetenskapsrådet\b|\bvr\b", "vr.se"),
    (r"\bhorizon\b|\beu\b", "ec.europa.eu"),
    (r"\bvinnova\b", "vinnova.se"),
]

def detect_domain_hint(q: str) -> str | None:
    ql = q.lower()
    for pat, dom in AGENCY_HINTS:
        if re.search(pat, ql):
            return dom
    return None
# ==================================================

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


# ========================
# 💬 Streaming LLM-svar
# ========================
async def stream_llm(prompt: str, lang: str = "sv"):
    """
    Streamar svar token-för-token med språkanpassning.
    """
    for token in gpt4o_generate_stream(prompt, lang=lang):
        yield f"data: {json.dumps({'token': token})}\n\n"
    yield f"data: {json.dumps({'done': True})}\n\n"


@app.post("/chat/stream")
async def chat_stream(req: Request):
    """
    Huvudendpoint för chatten — tar emot en fråga, hittar relevant kontext,
    och streamar svaret på samma språk som frågan.
    """
    body = await req.json()
    q = body.get("message", "")
    if not store:
        return StreamingResponse(stream_llm("Ingen data indexerad."), media_type="text/event-stream")

    # 🌍 Språkdetektion
    try:
        lang = detect(q)
    except:
        lang = "sv"

    # 🎯 Domänhint (MSB/Energimyndigheten/…)
    domain_hint = detect_domain_hint(q)
    if domain_hint:
        print(f"🔎 Domain hint: {domain_hint}")

    # 🔎 Hämta kontext: bredare k och domän-boost
    q_emb = embed(model, [q])
    k = 24
    # Kräver att VectorStore.search stödjer domain_hint och return_meta
    ctx_chunks = store.search(q_emb, k=k, domain_hint=domain_hint, return_meta=True)
    context = "\n\n".join([c["text"] for c in ctx_chunks])

    # ↩️ Fallback om kontexten är tunn
    if len(context) < 800:
        print("↩️ Fallback: breddar utan domänhint")
        ctx_chunks = store.search(q_emb, k=30, domain_hint=None, return_meta=True)
        context = "\n\n".join([c["text"] for c in ctx_chunks])

    # 🧠 Bygg prompt med språkinfo
    style = detect_question_style(q)
    prompt = (
        build_prompt(context, q, lang=lang)  # behåller din signatur
        + f"\n\n⚙️ Språk: {lang.upper()} — svara helt på detta språk (översätt allt utom svenska myndighetsnamn)."
        + f"\n\nSvarsstil: {style}"
    )

    print(f"⚡ Skickar prompt till GPT-4o-mini ({lang}, {len(prompt)} tecken)")
    return StreamingResponse(stream_llm(prompt, lang=lang), media_type="text/event-stream")