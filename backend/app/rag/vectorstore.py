# app/rag/vectorstore.py
import numpy as np
from urllib.parse import urlparse

# ⚙️ Konstanter
DOMAIN_BOOST = 3.0      # stark boost om källa matchar domain_hint
TEXT_BONUS   = 0.5      # liten extra bonus om domännyckel nämns i texten
MIN_CANDIDATES = 200    # hämta minst så här många från FAISS innan re-ranking
FALLBACK_INJECT = 3     # hur många domän-träffar vi kan injicera i fallback

def _domain(u: str) -> str:
    try:
        return urlparse(u).netloc.lower()
    except Exception:
        return ""

def _dom_match(source_domain: str, hint: str) -> bool:
    """Robust domänjämförelse: hanterar www., suffix/prefix och inklusion."""
    if not source_domain or not hint:
        return False
    sd = source_domain.lower()
    hd = hint.lower()
    if sd.startswith("www."): sd = sd[4:]
    if hd.startswith("www."): hd = hd[4:]
    return (sd == hd) or sd.endswith(hd) or hd.endswith(sd) or (hd in sd)

class VectorStore:
    def __init__(self, faiss_index, chunks):
        self.index = faiss_index
        self.chunks = chunks

    def _rerank(self, idxs, dists, domain_hint: str | None = None):
        """Re-ranka FAISS-resultat med domänboost och liten textbonus."""
        items = []
        base_token = domain_hint.split(".")[0].lower() if domain_hint else None

        for i, d in zip(idxs, dists):
            meta = self.chunks[i]
            dom = _domain(meta["source"])
            base = -float(d)  # högre är bättre
            score = base

            # stark boost vid riktig domänmatch
            if domain_hint and _dom_match(dom, domain_hint):
                score += DOMAIN_BOOST
            # liten bonus om domännyckeln nämns i texten
            elif base_token and base_token in meta["text"].lower():
                score += TEXT_BONUS

            items.append((score, i, meta))

        items.sort(key=lambda x: x[0], reverse=True)
        return items

    def search(self, q_emb, k: int = 8, domain_hint: str | None = None, return_meta: bool = False):
        """
        Sök i FAISS, re-ranka med domänboost och returnera top-k resultat.
        """
        # ✔️ Endast två små ändringar här:
        q = np.asarray(q_emb, dtype="float32")   # (1) asarray
        if q.ndim == 1:                          # (2) shape-guard
            q = q[None, :]                       #    gör (1, dim)

        n_candidates = max(MIN_CANDIDATES, 5 * k)

        D, I = self.index.search(q, n_candidates)
        idxs = I[0]
        dists = D[0]

        ranked = self._rerank(idxs, dists, domain_hint)

        if domain_hint:
            # 1) Prioritera träffar från rätt domän om vi har "tillräckligt många"
            dom_ranked = [t for t in ranked if _dom_match(_domain(t[2]["source"]), domain_hint)]
            if len(dom_ranked) >= max(6, k // 2):
                ranked = dom_ranked + [t for t in ranked if t not in dom_ranked]

            top = ranked[:k]

            # 2) Fallback-inject: säkerställ att några rätt-domän-träffar syns
            has_domain = any(_dom_match(_domain(m["source"]), domain_hint) for _, _, m in top)
            if not has_domain:
                domain_candidates = dom_ranked  # redan filtrerade ovan
                if domain_candidates:
                    num_swap = min(FALLBACK_INJECT, k, len(domain_candidates))
                    top = ranked[: k - num_swap] + domain_candidates[:num_swap]
        else:
            top = ranked[:k]

        if return_meta:
            return [m for _, _, m in top]
        return [m["text"] for _, _, m in top]