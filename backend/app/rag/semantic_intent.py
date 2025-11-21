import numpy as np
from app.rag.embeddings import embed

RELEVANT_EXAMPLES = [
    "What grants are available for AI research?",
    "How do I apply for Vinnova funding?",
    "Deadline for Horizon Europe calls",
    "Budget requirements for research grants",
    "Who can apply for Forte funding?",
    "Vilka bidrag finns för digitalisering?",
    "Hur ansöker jag om forskningsstöd?",
    "What funding is available for digital?",
    "Grants for digital innovation",
    "Digital transformation funding",
    "Horizon Europe digital grants",
    "EU funding for technology",
    "Advanced digitalisation grants",
    "Budget limitations for grants",
    "Consortium requirements for grants",
    "Budget för hållbar utveckling projekt",
    "Solenergi bidrag behörighetskrav",
    "VR consortium requirements international",
    "Energimyndigheten bidrag förnybar energi",
    "Behörighetskrav för forskningsbidrag",
    "Formas budget sustainability projects",
]

IRRELEVANT_EXAMPLES = [
    "What's the weather today?",
    "Tell me a joke",
    "Recipe for meatballs",
    "Who won the World Cup?",
    "How old is the king of Sweden?",
    "What time is it?",
    "Translate this to Spanish",
    "Best restaurants in Stockholm",
]


_RELEVANT_EMBEDS = None
_IRRELEVANT_EMBEDS = None

def _load_relevance_embeddings():
    global _RELEVANT_EMBEDS, _IRRELEVANT_EMBEDS
    if _RELEVANT_EMBEDS is None:
        _RELEVANT_EMBEDS = np.array(embed(None, RELEVANT_EXAMPLES))
        _IRRELEVANT_EMBEDS = np.array(embed(None, IRRELEVANT_EXAMPLES))

def is_relevant_query(query: str, threshold: float = 0.4) -> bool:
    """
    Check if query is funding-related using semantic similarity
    """
    
    agency_keywords = [
        'vinnova', 'energimyndigheten', 'forte', 'formas', 'vetenskapsrådet', 'vr',
        'tillvaxtverket', 'tillväxtverket', 'horizon', 'ssf', 'strategiska'
    ]
    query_lower = query.lower()
    if any(agency in query_lower for agency in agency_keywords):
        print(f"✅ Relevance bypass: query mentions agency")
        return True
    
    
    research_terms = [
        'quantum', 'blockchain', 'ai', 'machine learning', 'biotech', 'nanotech',
        'space', 'energy', 'health', 'climate', 'sustainability', 'innovation',
        'research', 'forskning', 'teknologi', 'technology', 'vetenskap', 'science',
        'digitalisering', 'digitalization', 'hållbarhet', 'grants', 'bidrag',
        'funding', 'finansiering', 'utlysningar', 'calls', 'forskare', 'researcher'
    ]
    has_research_term = any(term in query_lower for term in research_terms)
    
    _load_relevance_embeddings()
    
    q_embed = np.array(embed(None, [query])[0])
    
    
    q_norm = q_embed / (np.linalg.norm(q_embed) + 1e-10)
    rel_norm = _RELEVANT_EMBEDS / (np.linalg.norm(_RELEVANT_EMBEDS, axis=1, keepdims=True) + 1e-10)
    irrel_norm = _IRRELEVANT_EMBEDS / (np.linalg.norm(_IRRELEVANT_EMBEDS, axis=1, keepdims=True) + 1e-10)
    
    
    rel_sim = float(np.max(np.dot(rel_norm, q_norm)))
    irrel_sim = float(np.max(np.dot(irrel_norm, q_norm)))
    
    
    effective_threshold = 0.25 if has_research_term else threshold
    is_rel = rel_sim > irrel_sim and rel_sim > effective_threshold
    
    print(f"🛡️ Relevance: {query[:50]}... → {'✅' if is_rel else '❌'} (rel:{rel_sim:.2f}, irrel:{irrel_sim:.2f})")
    return is_rel


INTENT_LABELS = {
    "find_calls_for_idea": "Jag vill hitta forskningsutlysningar eller bidrag som passar min idé.",
    "consortium_requirements": "Jag vill veta vilka krav som gäller för konsortium och samarbeten.",
    "application_process": "Jag vill veta hur man ansöker om finansiering, steg för steg.",
    "reporting": "Jag vill veta hur jag rapporterar eller redovisar resultat för mitt projekt.",
    "eligibility": "Jag vill veta vem som får söka – vilka organisationer eller företag som är behöriga.",
    "general": "En otydlig eller bred fråga som inte matchar de andra kategorierna."
}

def _predict_fallback_embeddings(q: str, model, sim_threshold: float = 0.35) -> str:
    """
    Jämför embedding av frågan mot embedding av varje intent-beskrivning.
    Returnerar det mest semantiskt lika intentet.
    """
    try:
        q_emb = embed(model, [q])[0]
        label_texts = list(INTENT_LABELS.values())
        label_embs = embed(model, label_texts)

        q_emb = np.asarray(q_emb, dtype=float)
        label_embs = np.asarray(label_embs, dtype=float)
        q_emb /= (np.linalg.norm(q_emb) + 1e-12)
        label_embs /= (np.linalg.norm(label_embs, axis=1, keepdims=True) + 1e-12)

        sims = np.dot(label_embs, q_emb)
        keys = list(INTENT_LABELS.keys())
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_intent = keys[best_idx]

        if best_score < sim_threshold:
            return "general"
        return best_intent
    except Exception as e:
        print(f"[semantic_intent] ⚠️ Fallback-inferenz fel: {e}")
        return "general"

def detect_intent_semantic(q: str, model=None) -> str:
    """
    Publik funktion: använder endast embedding-jämförelse (ingen KNN längre).
    """
    return _predict_fallback_embeddings(q, model)


def filter_relevant_grants(query: str, grants: list, threshold: float = 0.55) -> list:
    """
    Filter grants to keep only those semantically relevant to the query.
    Uses cosine similarity between query and grant title/description.
    
    Args:
        query: User's search query (e.g., "ai utlysningar vinnova")
        grants: List of grant dicts with 'title' and 'description' keys
        threshold: Minimum similarity score (0-1) to keep a grant
    
    Returns:
        Filtered list of grants that are semantically relevant
    
    Example:
        Query: "ai grants"
        Grants: ["AI for industry", "Digital infrastructure", "ML research"]
        Returns: ["AI for industry", "ML research"] (filters out unrelated)
    """
    
    if not grants:
        return []
    
    try:
       
        query_embed = np.array(embed(None, [query])[0])
        query_norm = query_embed / (np.linalg.norm(query_embed) + 1e-10)
        
        # Create combined text for each grant (title + description snippet)
        grant_texts = []
        for g in grants:
            title = g.get('title', '')
            desc = g.get('description', '')[:200]  # First 200 chars of description
            combined = f"{title}. {desc}"
            grant_texts.append(combined)
        
        # Embed all grants at once (efficient batch embedding)
        grant_embeds = np.array(embed(None, grant_texts))
        grant_norms = grant_embeds / (np.linalg.norm(grant_embeds, axis=1, keepdims=True) + 1e-10)
        
        # Calculate cosine similarity for each grant
        similarities = np.dot(grant_norms, query_norm)
        
        # Filter grants above threshold
        filtered_grants = []
        filtered_count = 0
        
        for i, grant in enumerate(grants):
            sim_score = float(similarities[i])
            grant_copy = grant.copy()
            grant_copy['relevance_score'] = sim_score 
            
            if sim_score >= threshold:
                filtered_grants.append(grant_copy)
            else:
                filtered_count += 1
                title_preview = grant.get('title', 'No title')[:60]
                print(f"   🧹 Filtered (score={sim_score:.3f}): {title_preview}")
        
        print(f"🎯 Grant filtering: {len(grants)} → {len(filtered_grants)} relevant (removed {filtered_count})")
        
        # Sort by relevance score (highest first)
        filtered_grants.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
        
        return filtered_grants
    
    except Exception as e:
        print(f"⚠️ Grant filtering failed: {e}, returning original grants")
        return grants