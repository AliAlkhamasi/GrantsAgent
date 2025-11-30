"""
Vector Search Module

Handles semantic vector search with cross-language support, 
query expansion, and hybrid reranking.
"""

import re
from typing import List, Dict, Any, Optional
from datetime import datetime, date
import numpy as np
from openai import OpenAI

from app.db.db import get_connection
from app.rag.embeddings import embed
from app.rag.query_processing.expansion import expand_query_with_synonyms
from app.rag.config.agencies import map_domain_to_source
from app.core.cache import get_cached_embedding, save_embedding

openai_client = OpenAI()


def _to_pgvector_literal(vec: List[float]) -> str:
    """Konverterar lista till pgvector-format."""
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def fuse_query_embeddings(emb_list: List[List[float]], weights: Optional[List[float]] = None) -> np.ndarray:
    """
    Fusionerar flera embeddings till en viktat medelvärde.
    
    Args:
        emb_list: List of embeddings to fuse
        weights: Optional weights for each embedding
        
    Returns:
        Fused embedding vector
    """
    if not emb_list:
        raise ValueError("No embeddings to fuse.")
    vecs = np.array(emb_list, dtype=float)
    
    # L2-normalisera
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs = vecs / norms
    
    if weights is None:
        weights = [1.0] * len(vecs)
    w = np.array(weights, dtype=float).reshape(-1, 1)
    w = w / (np.sum(w) + 1e-12)
    
    fused = np.sum(vecs * w, axis=0)
    fused = fused / (np.linalg.norm(fused) + 1e-12)
    return fused

def embed_with_cache(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """
    Embed texts with Redis caching.
    """
    from app.rag.embeddings import embed
    
    embeddings = []
    uncached_texts = []
    uncached_indices = []
    
    for i, text in enumerate(texts):
        cached = get_cached_embedding(text, model)
        if cached:
            embeddings.append(cached)
        else:
            embeddings.append(None)
            uncached_texts.append(text)
            uncached_indices.append(i)
    
    if uncached_texts:
        print(f"🔥 EMBEDDING API CALL: {len(uncached_texts)} texts")
        fresh_embeddings = embed(None, uncached_texts)
        
        for idx, text, emb in zip(uncached_indices, uncached_texts, fresh_embeddings):
            embeddings[idx] = emb
            save_embedding(text, emb, model)
    else:
        print(f"⚡ ALL EMBEDDINGS FROM CACHE: {len(texts)} texts")
    
    return embeddings


def translate_query_cross_language(q: str) -> str:
    """
    Translates query to the OTHER language (Swedish↔English).
    No language detection needed - GPT figures it out.
    
    Args:
        q: Original query
        
    Returns:
        Translated query
    """
    try:
        translation_prompt = f"""Translate this query to the OTHER language:
- If Swedish → translate to English
- If English → translate to Swedish
- Keep technical terms (AI, machine learning, etc)
- Keep it concise

Query: {q}
Translation:"""
        
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": translation_prompt}],
            temperature=0.1,
            max_tokens=100
        )
        translated = completion.choices[0].message.content.strip()
        print(f"🌍 Cross-language translation: '{q[:40]}...' → '{translated[:40]}...'")
        return translated
    except Exception as e:
        print(f"⚠️ Translation failed: {e}, using original")
        return q


def get_fused_query_vector(q: str) -> List[np.ndarray]:
    """
    Skapar TVÅ fusionerade query-vektorer för cross-language search:
    1. Original language + expansions
    2. Translated language + expansions
    
    Returns: [fused_original, fused_translated]
    """
    # 1. Original language expansion
    variants_original = expand_query_with_synonyms(q)
    print(f"🔍 Original query expansion: {q[:40]}... → {len(variants_original)} variants")
    
    # 2. Translate to other language and expand
    translated = translate_query_cross_language(q)
    variants_translated = expand_query_with_synonyms(translated)
    print(f"🔍 Translated query expansion: {translated[:40]}... → {len(variants_translated)} variants")
    
    embs_orig = embed_with_cache(variants_original)
    embs_trans = embed_with_cache(variants_translated)
    
    # 4. Fuse separately with weights
    w0_orig = 3.0  # Original query gets highest weight
    w_exp = 1.0    # Expansions get lower weight
    weights_orig = [w0_orig] + [w_exp] * (len(embs_orig) - 1)
    
    w0_trans = 2.5  # Translated query gets slightly lower weight than original
    weights_trans = [w0_trans] + [w_exp] * (len(embs_trans) - 1)
    
    fused_orig = fuse_query_embeddings(embs_orig, weights=weights_orig)
    fused_trans = fuse_query_embeddings(embs_trans, weights=weights_trans)
    
    print(f"✅ Generated 2 fused vectors for cross-language search")
    return [fused_orig, fused_trans]

def search_calls_pg_improved(
    query: str,
    top_k: int = 20,
    domain_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Vektorsökning med:
    1. Cross-language search (Swedish + English vectors)
    2. Domain filtering
    3. Hybrid re-ranking with MULTIPLICATIVE bonuses
    
    Args:
        query: User query
        top_k: Number of results to return
        domain_hint: Optional agency domain filter
        
    Returns:
        List of grant dictionaries with scores
    """
    
    # 1) Skapa TVÅ fusionerade query-vektorer (original + translated)
    q_vecs = get_fused_query_vector(query)  
    
    # 2) Detektera source från domain hint
    src = map_domain_to_source(domain_hint)
    
    # 3) Search with BOTH vectors and merge results
    all_results_by_id: Dict[tuple, Dict[str, Any]] = {}  
    search_limit = top_k * 4 
    
    for vec_idx, q_vec in enumerate(q_vecs):
        vec_lit = _to_pgvector_literal(q_vec.tolist())
        lang_label = "original" if vec_idx == 0 else "translated"
        print(f"🔍 Searching with {lang_label} language vector...")
        
        # Build SQL dynamically
        if src:
            sql = """
                SELECT
                    id, source, title, description, url, deadline, taxonomy_tags, section_chunks,
                    1 - (embedding <=> %s::vector) AS score
                FROM calls
                WHERE embedding IS NOT NULL AND source = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """
            query_params = [vec_lit, src, vec_lit, search_limit]
        else:
            sql = """
                SELECT
                    id, source, title, description, url, deadline, taxonomy_tags, section_chunks,
                    1 - (embedding <=> %s::vector) AS score
                FROM calls
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """
            query_params = [vec_lit, vec_lit, search_limit]
        
        conn = get_connection()
        cur = conn.cursor()
        try:
            cur.execute(sql, query_params)
            rows = cur.fetchall()
            
            if not rows:
                print(f"⚠️ No results from {lang_label} vector")
                continue
            
            print(f"✅ Found {len(rows)} results from {lang_label} vector")
            
            # Process and add to merged results with rank
            for rank_idx, row in enumerate(rows, 1):
                if isinstance(row, dict):
                    r = row
                else:
                    cols = [c[0] for c in cur.description]
                    r = {cols[i]: row[i] for i in range(len(cols))}
                
                title = r.get('title', '')
                url = r.get('url', '')
                unique_key = (title[:100].strip(), url)
                base_score = r.get('score', 0)
                
                # Keep best score for each grant across both language searches
                if unique_key not in all_results_by_id:
                    all_results_by_id[unique_key] = r
                    all_results_by_id[unique_key]['base_score'] = base_score
                    all_results_by_id[unique_key]['rank'] = rank_idx 
                else:
                    # Update if this language vector gave better score
                    if base_score > all_results_by_id[unique_key].get('base_score', 0):
                        all_results_by_id[unique_key]['base_score'] = base_score
                        all_results_by_id[unique_key]['rank'] = rank_idx 
        
        finally:
            cur.close()
            conn.close()
    
    if not all_results_by_id:
        print("⚠️ Inga resultat från cross-language search")
        return []
    
    # Convert back to list
    merged_rows = list(all_results_by_id.values())
    print(f"🔗 Merged cross-language results: {len(merged_rows)} unique grants")
    
    # Remove grants with passed deadlines
    today = date.today()
    
    active_rows = []
    expired_count = 0
    
    for r in merged_rows:
        deadline_str = r.get('deadline')
        
        # If no deadline, keep it (assume open)
        if not deadline_str or deadline_str == 'Ej angiven':
            active_rows.append(r)
            continue
        
        # Try to parse deadline
        try:
            # Handle various formats: "2025-04-29", "2024-09-05", etc.
            if isinstance(deadline_str, str):
                # Try ISO format first (YYYY-MM-DD)
                deadline_date = datetime.strptime(deadline_str[:10], '%Y-%m-%d').date()
            elif isinstance(deadline_str, (datetime, date)):
                deadline_date = deadline_str if isinstance(deadline_str, date) else deadline_str.date()
            else:
                # Unknown format, keep it
                active_rows.append(r)
                continue
            
            # Check if deadline has passed
            if deadline_date >= today:
                active_rows.append(r)
            else:
                expired_count += 1
        
        except (ValueError, TypeError, AttributeError):
            # If we can't parse the deadline, keep it (better safe than sorry)
            active_rows.append(r)
    
    if expired_count > 0:
        print(f"🧹 Deadline filter: removed {expired_count} expired grants ({len(merged_rows)} → {len(active_rows)})")
    
    merged_rows = active_rows
    
    # 4) Hybrid re-ranking: base_score + MULTIPLICATIVE keyword bonuses
    query_terms = set(query.lower().split())
    query_lower = query.lower()
    scored_results: List[Dict[str, Any]] = []
    
    for r in merged_rows:
        base_score = r.get('base_score', 0)
        title = (r.get('title') or '').lower()
        desc = (r.get('description') or '').lower()
        
        # KEYWORD MATCHING
        keyword_bonus = 0.0
        
        # Call name phrases (multi-word matches)
        call_name_patterns = [
            r'for (?:the )?([A-Z][A-Za-z\s]+?)(?:\s+grant|\s+in|\s+for)',
            r'about (?:the )?([A-Z][A-Za-z\s]+?)(?:\s+grant|\s+in|\s+for)',
            r'(?:grant|call|funding)\s+(?:for|about)\s+([A-Z][A-Za-z\s]+)',
            r'\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)+)\b',
        ]
        
        for pattern in call_name_patterns:
            match = re.search(pattern, query)
            if match:
                potential_call_name = match.group(1).strip().lower()
                if potential_call_name in title:
                    keyword_bonus += 0.5  # Scaled down for multiplicative
                    break
        
        # DYNAMIC TOPIC EXTRACTION for bonus only (not hard filtering)
        stop_words = {
            'the', 'a', 'an', 'for', 'in', 'on', 'at', 'to', 'of', 'and', 'or',
            'grants', 'grant', 'bidrag', 'funding', 'finansiering', 'utlysningar',
            'calls', 'call', 'research', 'forskning', 'inom', 'för', 'från'
        }
        topic_words_bonus = [term for term in query_terms if term not in stop_words and len(term) > 1]
        
        for topic in topic_words_bonus:
            if topic in title:
                keyword_bonus += 0.8  # Strong boost for title matches
            elif topic in desc:
                keyword_bonus += 0.4  # Medium boost for description matches
        
        # MULTIPLICATIVE SCORING: Bonuses amplify good matches, don't rescue bad ones
        bonus_multiplier = 1.0 + keyword_bonus
        final_score = base_score * bonus_multiplier
        
        r['final_score'] = final_score
        r['score'] = base_score  # Keep original for compatibility
        r['bonus_multiplier'] = bonus_multiplier
        scored_results.append(r)
    
    # Sort by final_score
    scored_results.sort(key=lambda x: x.get('final_score', 0), reverse=True)
    
    # Threshold: 0.45 gives buffer for legitimate matches (0.55-0.75 typical range)
    min_final_score = 0.45 
    original_count = len(scored_results)
    scored_results = [r for r in scored_results if r.get('final_score', 0) >= min_final_score]
    
    if len(scored_results) < original_count:
        print(f"🧹 Final score filtering: {original_count} → {len(scored_results)} grants (removed {original_count - len(scored_results)} low-scoring)")
    
    # Show base vs final scores
    print(f"\n{'='*80}")
    print(f"📊 DETAILED SCORES - Top {min(10, len(scored_results))} results")
    print(f"{'='*80}")
    for i, r in enumerate(scored_results[:10], 1):
        title_str = (r.get('title') or 'Utan titel')[:70]
        base = r.get('base_score', 0)
        final = r.get('final_score', 0)
        multiplier = r.get('bonus_multiplier', 1.0)
        src = r.get('source', '?')
        
        print(f"\n  {i}. [{src}] {title_str}")
        print(f"     Base: {base:.4f} × {multiplier:.2f} = Final: {final:.4f}")
    print(f"\n{'='*80}\n")
    
    return scored_results[:top_k]


def fetch_calls_by_urls(urls: List[str]) -> List[Dict[str, Any]]:
    """
    Hämtar fullständiga call-rader från DB baserat på URL (för follow-ups).
    
    Args:
        urls: List of grant URLs
        
    Returns:
        List of grant dictionaries
    """
    if not urls:
        return []
    
    conn = get_connection()
    cur = conn.cursor()
    try:
        sql = """
            SELECT
                id, source, title, description, url, deadline, taxonomy_tags, section_chunks,
                0.0 AS score
            FROM calls
            WHERE url = ANY(%s);
        """
        cur.execute(sql, (urls,))
        rows = cur.fetchall()
        if not rows:
            print("⚠️ fetch_calls_by_urls: inga rader hittades för tidigare utlysningar")
            return []
        
        # Filter by deadline (same as in search_calls_pg_improved)
        today = date.today()
        
        result: List[Dict[str, Any]] = []
        expired_count = 0
        
        for row in rows:
            # RealDictCursor → rows är redan dictar
            if isinstance(row, dict):
                r = dict(row)
            else:
                # fallback om du byter cursor i framtiden
                cols = [c[0] for c in cur.description]
                r = {cols[i]: row[i] for i in range(len(cols))}
            
            r["final_score"] = r.get("final_score", r.get("score", 0.0) or 0.0)
            
            # Check deadline
            deadline_str = r.get('deadline')
            should_include = True
            
            if deadline_str and deadline_str != 'Ej angiven':
                try:
                    if isinstance(deadline_str, str):
                        deadline_date = datetime.strptime(deadline_str[:10], '%Y-%m-%d').date()
                    elif isinstance(deadline_str, (datetime, date)):
                        deadline_date = deadline_str if isinstance(deadline_str, date) else deadline_str.date()
                    else:
                        deadline_date = None
                    
                    if deadline_date and deadline_date < today:
                        should_include = False
                        expired_count += 1
                
                except (ValueError, TypeError, AttributeError):
                    # Can't parse, keep it
                    pass
            
            if should_include:
                result.append(r)
        
        if expired_count > 0:
            print(f"🧹 fetch_calls_by_urls: filtered out {expired_count} expired grants")
        
        print(f"🧵 fetch_calls_by_urls: hämtade {len(result)} active calls från DB")
        return result
    finally:
        cur.close()
        conn.close()