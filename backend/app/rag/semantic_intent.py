# app/rag/semantic_intent.py
import os
import pickle
import numpy as np
from typing import Tuple, Optional
from app.rag.embeddings import embed

# Fallback-beskrivningar ifall KNN saknas (används för enkel embeddings-fallback)
INTENT_LABELS = {
    "find_calls_for_idea": "Jag har en idé och vill veta vilka forskningsutlysningar eller finansieringsmöjligheter jag kan söka.",
    "consortium_requirements": "Jag vill veta vilka krav som gäller för att delta i ett konsortium, som SME, storföretag eller forskningspartner.",
    "application_process": "Jag vill veta hur man ansöker om finansiering, forskningsstöd eller bidrag, och vilka steg som krävs.",
    "reporting": "Jag vill veta hur man rapporterar, redovisar eller återrapporterar projektresultat eller ekonomi.",
    "eligibility": (
        "Jag vill veta vem som får söka forskningsmedel, vilka som är behöriga att ansöka, "
        "vilka organisationer, företag, universitet, kommuner eller forskningsinstitut som kan delta, "
        "vilka krav som gäller för SME eller stora företag, och ev. begränsningar för utländska aktörer."
    ),
    "general": "En otydlig eller mycket bred fråga som inte matchar övriga kategorier."
}

# Var modellen förväntas ligga
_DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "intent_knn.pkl")

# Laddad KNN-modell (global cache)
_KNN = None
_LABELS = None  # ordningen på etiketter som KNN tränats med
_DEBUG = os.getenv("INTENT_DEBUG", "0") == "1"

def _load_knn(path: str = _DEFAULT_MODEL_PATH) -> bool:
    """Försök ladda seraliserad KNN-intentmodell."""
    global _KNN, _LABELS
    if _KNN is not None:
        return True
    if not os.path.exists(path):
        print(f"[semantic_intent] Ingen KNN-modell hittad på {path} — använder fallback.")
        return False
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        _KNN = obj["knn"]
        # labels/texts sparas bara för ev. debug/insyn
        _LABELS = obj.get("labels", None)
        print(f"[semantic_intent] ✅ KNN-intentmodell laddad ({path})")
        return True
    except Exception as e:
        print(f"[semantic_intent] ⚠️ Kunde inte ladda KNN-modellen: {e}")
        return False

def _predict_knn(q: str, model, sim_threshold: float = 0.35) -> str:
    """
    Prediktera intent med KNN. Eftersom KNN (metric='cosine') returnerar distans (0=identisk),
    beräknar vi sim = 1 - dist. Om högsta sim < sim_threshold -> 'general'.
    """
    q_emb = embed(model, [q])[0]
    # kneighbors för att kolla närmsta granne och dess distans
    try:
        dists, idxs = _KNN.kneighbors([q_emb], n_neighbors=1)
        d = float(dists[0][0])        # cosine distance
        sim = 1.0 - d                 # cosine similarity
        pred = _KNN.predict([q_emb])[0]
        if _DEBUG:
            print(f"[semantic_intent] KNN: best_sim={sim:.3f} pred={pred}")
        if sim < sim_threshold:
            return "general"
        return pred
    except Exception as e:
        print(f"[semantic_intent] ⚠️ KNN-inferenz fel: {e}")
        return "general"

def _predict_fallback_embeddings(q: str, model) -> str:
    """
    Fallback: jämför embedding av frågan mot embeddings av INTENT_LABELS-beskrivningar.
    """
    try:
        q_emb = embed(model, [q])[0]
        label_texts = list(INTENT_LABELS.values())
        label_embs = embed(model, label_texts)

        q_emb = np.asarray(q_emb, dtype=float)
        label_embs = np.asarray(label_embs, dtype=float)

        eps = 1e-12
        q_emb = q_emb / (np.linalg.norm(q_emb) + eps)
        label_embs = label_embs / (np.linalg.norm(label_embs, axis=1, keepdims=True) + eps)

        sims = np.dot(label_embs, q_emb)
        keys = list(INTENT_LABELS.keys())
        best_idx = int(np.argmax(sims))
        best_intent = keys[best_idx]
        best_score = float(sims[best_idx])

        if _DEBUG:
            print("[semantic_intent] Fallback sims:", dict(zip(keys, [round(float(x), 3) for x in sims])))

        # tröskel mot 'general'
        if best_score < 0.32:
            return "general"
        return best_intent
    except Exception as e:
        print(f"[semantic_intent] ⚠️ Fallback-inferenz fel: {e}")
        return "general"

def detect_intent_semantic(q: str, model) -> str:
    """
    Publik funktion: försök KNN först; om saknas — kör fallback med embeddings.
    """
    if _load_knn():
        return _predict_knn(q, model)
    return _predict_fallback_embeddings(q, model)