from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from contextlib import asynccontextmanager
import json, os, pickle
import faiss
from langdetect import detect
import re  # ← NYTT
import numpy as np

from app.rag.embeddings import get_model, embed
from app.rag.vectorstore import VectorStore
from app.rag.llm import gpt4o_generate_stream  # GPT-4o-mini streaming
from app.rag.prompt import build_prompt
from app.rag.utils import detect_question_style
from app.ingestion.crawler import crawl_and_index
from app.ingestion.kallor import ALL_URLS  # ✅ Importera alla källor från kallor.py
from app.rag.semantic_intent import detect_intent_semantic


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
    Tar emot en fråga, identifierar intent och domän, hittar relevant kontext via FAISS,
    och streamar svaret med GPT-4o-mini.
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

    # 🧭 Intent-detektion (semantisk)
    intent = detect_intent_semantic(q, model)
    print(f"🧭 Intent: {intent}")

    # 🎯 Domänhint (valfritt – baserat på texten i frågan)
    domain_hint = detect_domain_hint(q)
    if domain_hint:
        print(f"🔎 Domain hint: {domain_hint}")

    # 🔍 Sök kontext (bredare om frågan är längre)
    k = 24 if len(q) > 50 else 12

    # ⬆️ Bumpa k för vissa intents
    if intent in ("application_process", "consortium_requirements"):
        k = max(k, 32 if intent == "consortium_requirements" else 25)
    elif intent == "find_calls_for_idea":
        k = max(k, 30)
    elif intent == "eligibility":
        k = max(k, 22)
    elif intent == "reporting":
        k = max(k, 20)

    # 🧠 Intent-styrd query expansion (flera semantiska sökfrågor)
    queries = [q]
    if intent == "consortium_requirements":
        queries += [
            "konsortium krav",
            "Vem kan söka",
            "Villkor utlysning",
            "medfinansiering",
            "roller koordinator partner",
            "SME storföretag krav",
        ]
    elif intent == "eligibility":
        queries += [
            "Vem kan söka",
            "Sökande behörighet",
            "organisationer som får delta",
        ]
    elif intent == "application_process":
        queries += [
            "så här fyller du i ansökan",
            "ansökningsprocess e-tjänst",
        ]
    elif intent == "find_calls_for_idea":
        queries += [
            "aktuella utlysningar",
            "hitta finansiering",
        ]

    # 💡 Dra semantiskt mot rätt källa om vi har domänhint
    if domain_hint:
        # bilägg domänen som extra signal i hjälpfrågorna
        queries = [queries[0]] + [f"{q2} {domain_hint}" for q2 in queries[1:]]

    # 🔎 Kör sökning per query och merg:a unika chunks
    all_chunks = []
    seen = set()
    q_embeds = embed(model, queries)  # shape (n, d)
    for emb in q_embeds:
        emb2d = np.expand_dims(emb, axis=0)  # behåll batch-dimensionen för FAISS
        res = store.search(emb2d, k=k, domain_hint=domain_hint, return_meta=True)
        for c in res:
            key = (c["source"], hash(c["text"]))
            if key not in seen:
                seen.add(key)
                all_chunks.append(c)

    # Om du vill se vad som faktiskt söktes:
    print(f"🔎 Queries: {queries}")
    print(f"🔎 Totalt mergade chunks: {len(all_chunks)}")

    # Ersätt tidigare ctx_chunks-variabel:
    ctx_chunks = all_chunks
    print(f"🧭 Intent: {intent} → k={k}  domain_hint={domain_hint}  queries={len(queries)}")

    # 🧩 Sätt ihop kontext + samla källor i ordning
    texts = []
    sources = set()
    source_order = []   # <-- ordnad lista för promptens KÄLLOR
    seen_urls = set()
    total_len = 0
    for c in ctx_chunks:
        t = c["text"]
        u = c["source"]
        total_len += len(t)
        if total_len > 12000:  # enkel cutoff för tokenlängd
            break
        texts.append(t)
        sources.add(u)
        if u not in seen_urls:
            seen_urls.add(u)
            source_order.append(u)

    context = "\n\n".join(texts)

    # ↩️ Fallback om kontexten är tunn
    if len(context) < 800:
        print("↩️ Fallback: breddar utan domänhint")
        emb = embed(model, [q])  # behåll batch-dimensionen
        res = store.search(emb, k=40, domain_hint=None, return_meta=True)
        # ersätt context och komplettera källor i ordning
        context = "\n\n".join([c["text"] for c in res])
        for c in res:
            u = c["source"]
            sources.add(u)
            if u not in seen_urls:
                seen_urls.add(u)
                source_order.append(u)

    # 🔎 Små hints per intent (styr stil/fokus)
    intent_hints = {
    "application_process": (
        "\n\nFokusera på en komplett, klickbar steg-för-steg-guide från rätt källa. "
        "Använd **exakt rubrik och ordalydelse** från KONTEKST när du nämner flikar eller steg "
        "(t.ex. 'Mina uppgifter', 'E-tjänster'). "
        "Undvik generella formuleringar som 'besök webbplatsen' - länka direkt till sidan som nämns i KONTEKST. "
        "Om flera källor finns, använd den mest specifika URL:en. "
        "Visa länkar i formatet `[länktext](URL)` utan att upprepa ordet 'Källa'. "
        "Avsluta svaret med en kort slutsats som börjar med '✅ Sammanfattning:' och sammanfattar de viktigaste stegen."
    ),

    "consortium_requirements": (
        "\n\nFokusera på krav för konsortier: minsta antal parter, roller, SME/storföretag, medfinansiering och vanliga fallgropar. "
        "**Gissa aldrig siffror** (t.ex. antal parter, procentsatser, TRL eller tidsfrister). "
        "Påpeka att kraven kan variera per utlysning och länka till **exakta avsnitt i KONTEKST** "
        "(t.ex. 'Villkor', 'Vem kan söka', 'Krav för deltagande'). "
        "Använd **exakt rubrik/ordalydelse** från KONTEKST när du refererar till avsnitt. "
        "Om antal/roller/medfinansiering nämns i KONTEKST: **citera ordagrant** med citattecken och lägg en direkt klickbar länk i formatet `[länktext](URL)`. "
        "Om sådana siffror/krav inte finns i KONTEKST: skriv uttryckligen att det varierar per utlysning och länka bara till relevant rubrik, utan egna tal. "
        "Om flera sidor länkar till samma plats, välj den **mest specifika**. "
        "Visa länkar i formatet `[länktext](URL)` utan att upprepa ordet 'Källa'. "
        "Avsluta med '✅ Sammanfattning:' och 1-2 meningar som lyfter huvudkraven samt minst en klickbar källa."
    ),

    "find_calls_for_idea": (
        "\n\n**VIKTIGT:** Lista endast utlysningar som finns i KONTEKST. "
        "Använd **exakt titel** och **exakt URL** från KONTEKST. "
        "För varje utlysning: skriv 1-2 meningar om varför den matchar användarens idé. "
        "Om det finns få konkreta träffar, gör en kort sektion 'Hitta utlysningar själv' med klickbara länkar "
        "till officiella sökportaler som nämns i KONTEKST (t.ex. 'Hitta finansiering', 'Mina sidor'). "
        "Visa länkar i formatet `[länktext](URL)` utan att upprepa ordet 'Källa'. "
        "Avsluta med '✅ Sammanfattning:' och en kort slutsats om hur användaren går vidare."
    ),

    "eligibility": (
        "\n\nFokusera på **vem som får söka** enligt KONTEKST: typer av organisationer, eventuella begränsningar och krav. "
        "Skriv att behörighet kan variera per utlysning och länka till avsnitt som heter 'Vem kan söka', 'Sökande' eller liknande. "
        "Om flera källor överlappar, välj den mest specifika. "
        "Visa länkar i formatet `[länktext](URL)` utan att upprepa 'Källa'. "
        "Avsluta med '✅ Sammanfattning:' och 1-2 meningar som tydliggör huvudregeln för vem som får söka."
    ),

    "reporting": (
        "\n\nFokusera på rapporteringsflödet: var, när och vilka dokument som ska lämnas in. "
        "Nämn endast formulär och steg som **finns i KONTEKST** och länka till rätt sida eller mall. "
        "Använd exakta rubriker från KONTEKST (t.ex. 'Rapportering', 'Slutrapport', 'Ekonomisk redovisning'). "
        "Visa länkar i formatet `[länktext](URL)` utan att upprepa ordet 'Källa'. "
        "Avsluta med '✅ Sammanfattning:' och 1-2 meningar som sammanfattar rapporteringsprocessen."
    ),

    "general": (
        "\n\nGe ett kort, informativt svar som sammanfattar relevanta delar ur KONTEKST. "
        "Använd tydliga rubriker och klickbara länkar i formatet `[länktext](URL)`. "
        "Avsluta med '✅ Sammanfattning:' som ger en översikt över huvudpunkterna."
    ),
}
    hint = intent_hints.get(intent, "")

    try:
        ordered_sources = list(source_order)  # redan i relevansordning
    except NameError:
        ordered_sources = sorted(
            list(sources),
            key=lambda u: (0 if (domain_hint and domain_hint in u) else 1, u)
        )

    # 💬 Bygg prompt med källor + hint
    style = detect_question_style(q)
    ordered_sources = source_order  # redan i relevansordning
    prompt = build_prompt(
        context,
        q,
        lang=lang,
        sources=ordered_sources,   # ⬅️ skickar in ordnade källor
        intent_hint=hint           # ⬅️ liten styrning per intent
    ) + f"\n\nSvarsstil: {style}"

    print(f"⚡ Skickar prompt ({lang}, intent={intent}, ctx={len(context)} tecken, src={len(ordered_sources)})")
    return StreamingResponse(stream_llm(prompt, lang=lang), media_type="text/event-stream")