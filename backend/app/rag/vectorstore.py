# app/rag/vectorstore.py
import numpy as np
from urllib.parse import urlparse

DOMAIN_BOOST = 2.0     # stark boost om källa matchar domain_hint
TEXT_BONUS   = 0.5     # liten extra bonus om domännyckel nämns i texten
MIN_CANDIDATES = 100   # hämta minst så här många från FAISS innan re-ranking
FALLBACK_INJECT = 3    # hur många domän-träffar vi kan injicera i fallback

def _domain(u: str) -> str:
    try:
        return urlparse(u).netloc.lower()
    except Exception:
        return ""

class VectorStore:
    def __init__(self, faiss_index, chunks):
        self.index = faiss_index
        self.chunks = chunks

    def _rerank(self, idxs, dists, domain_hint: str | None):
        items = []
        dom_key = None
        if domain_hint:
            # t.ex. "energiforsk.se" -> "energiforsk"
            dom_key = domain_hint.split(".")[0]

        for i, d in zip(idxs, dists):
            meta = self.chunks[i]
            dom = _domain(meta["source"])
            base = -float(d)  # högre är bättre
            score = base

            # robust domänmatchning (slut-jämförelse, inte bara substring)
            if domain_hint and (dom.endswith(domain_hint) or domain_hint.endswith(dom)):
                score += DOMAIN_BOOST

            # liten textbonus om domännyckel nämns i chunktexten
            if dom_key and dom_key in meta["text"].lower():
                score += TEXT_BONUS

            items.append((score, i, meta))

        items.sort(key=lambda x: x[0], reverse=True)
        return items

    def search(self, q_emb, k: int = 8, domain_hint: str | None = None, return_meta: bool = False):
        """
        Sök i FAISS, re-ranka med domän-boost och returnera top-k.
        - q_emb: np.ndarray med shape (1, dim)
        - domain_hint: t.ex. 'energiforsk.se'
        - return_meta: True -> returnera dictar {'text','source'} istället för bara text
        """
        q = np.array(q_emb, dtype="float32")
        n_candidates = max(MIN_CANDIDATES, 5 * k)

        D, I = self.index.search(q, n_candidates)
        idxs = I[0]
        dists = D[0]

        ranked = self._rerank(idxs, dists, domain_hint)

        if domain_hint:
            top = ranked[:k]
            has_domain = any(_domain(m["source"]).endswith(domain_hint) for _, _, m in top)
            if not has_domain:
                # injicera några domänkandidater om de finns
                domain_candidates = [t for t in ranked if _domain(t[2]["source"]).endswith(domain_hint)]
                if domain_candidates:
                    num_swap = min(FALLBACK_INJECT, k, len(domain_candidates))
                    top = ranked[: k - num_swap] + domain_candidates[:num_swap]
        else:
            top = ranked[:k]

        if return_meta:
            return [m for _, _, m in top]
        return [m["text"] for _, _, m in top]