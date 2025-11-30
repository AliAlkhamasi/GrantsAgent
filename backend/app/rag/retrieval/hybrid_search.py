"""
Hybrid Search Module

Combines multiple search strategies for maximum recall and precision:
1. Vector search (semantic similarity)
2. Keyword search (PostgreSQL Full-Text Search)
3. Fuzzy matching (Levenshtein distance for typos)

Merges results using Reciprocal Rank Fusion (RRF).
"""

from typing import List, Dict, Any, Optional
from datetime import date, datetime
from rapidfuzz import fuzz, process

from app.db.db import get_connection
from app.rag.config.agencies import map_domain_to_source
from app.rag.retrieval.vector_search import search_calls_pg_improved


def keyword_search_fts(
    query: str, 
    top_k: int = 20,
    domain_hint: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    PostgreSQL Full-Text Search using tsvector.
    
    Fast keyword matching with stemming and ranking.
    Works well for exact term matches and proper nouns.
    
    Args:
        query: User query
        top_k: Number of results to return
        domain_hint: Optional agency domain filter
        
    Returns:
        List of grant dictionaries with FTS rank scores
    """
    
    src = map_domain_to_source(domain_hint)
    
    # Use websearch_to_tsquery for natural query syntax
    # Supports: "AI grants" AND "vinnova", "sustainability" OR "environment"
    sql = """
        SELECT 
            id, source, title, description, url, deadline, taxonomy_tags, section_chunks,
            ts_rank(search_vector, websearch_to_tsquery('swedish', %s)) AS fts_rank
        FROM calls
        WHERE search_vector @@ websearch_to_tsquery('swedish', %s)
    """
    
    params = [query, query]
    
    if src:
        sql += " AND source = %s"
        params.append(src)
    
    sql += " ORDER BY fts_rank DESC LIMIT %s"
    params.append(top_k)
    
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        cur.execute(sql, params)
        rows = cur.fetchall()
        
        if not rows:
            print(f"⚠️ FTS search returned 0 results for '{query}'")
            return []
        
        # Convert to dict
        cols = [c[0] for c in cur.description]
        results = []
        for row in rows:
            result = {cols[i]: row[i] for i in range(len(cols))}
            results.append(result)
        
        print(f"🔍 FTS search: {len(results)} results")
        return results
    
    except Exception as e:
        print(f"⚠️ FTS search failed: {e}")
        return []
    
    finally:
        cur.close()
        conn.close()


def fuzzy_title_search(
    query: str,
    threshold: int = 70,
    top_k: int = 20,
    domain_hint: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Fuzzy matching on grant titles using Levenshtein distance.
    
    Catches typos and misspellings that vector/keyword search might miss.
    Uses rapidfuzz for efficient fuzzy string matching.
    
    Args:
        query: User query
        threshold: Minimum fuzzy match score (0-100)
        top_k: Number of results to return
        domain_hint: Optional agency domain filter
        
    Returns:
        List of grant dictionaries with fuzzy_score
    """
    
    src = map_domain_to_source(domain_hint)
    
    # Fetch all grants (or filtered by domain)
    sql = """
        SELECT id, source, title, description, url, deadline, taxonomy_tags, section_chunks
        FROM calls
        WHERE 1=1
    """
    
    params = []
    if src:
        sql += " AND source = %s"
        params.append(src)
    
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        cur.execute(sql, params)
        all_grants = cur.fetchall()
        
        if not all_grants:
            return []
        
        # Convert to dicts
        cols = [c[0] for c in cur.description]
        grants_list = []
        titles_list = []
        
        for row in all_grants:
            grant_dict = {cols[i]: row[i] for i in range(len(cols))}
            grants_list.append(grant_dict)
            titles_list.append(grant_dict.get('title', ''))
        
        # Fuzzy match using rapidfuzz
        matches = process.extract(
            query,
            titles_list,
            scorer=fuzz.WRatio,  # Weighted ratio for better accuracy
            limit=top_k,
            score_cutoff=threshold
        )
        
        if not matches:
            print(f"⚠️ Fuzzy search: 0 results above threshold {threshold}")
            return []
        
        # Build results
        results = []
        for match_text, score, idx in matches:
            grant = grants_list[idx].copy()
            grant['fuzzy_score'] = score
            results.append(grant)
        
        print(f"🔍 Fuzzy search: {len(results)} results (threshold={threshold})")
        return results
    
    except Exception as e:
        print(f"⚠️ Fuzzy search failed: {e}")
        return []
    
    finally:
        cur.close()
        conn.close()


def reciprocal_rank_fusion(
    result_lists: List[List[Dict[str, Any]]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Merges multiple ranked lists using Reciprocal Rank Fusion (RRF).
    
    RRF formula: score(d) = Σ 1/(k + rank(d))
    
    Benefits:
    - Doesn't require score normalization
    - Gives credit to documents appearing in multiple lists
    - Robust to outliers
    
    Args:
        result_lists: List of ranked result lists (each from different search method)
        k: Constant parameter (typically 60, controls how much lower ranks matter)
        
    Returns:
        Merged and re-ranked results
        
    Reference:
        Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009).
        "Reciprocal rank fusion outperforms condorcet and individual rank learning methods"
    """
    
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}
    
    for result_list in result_lists:
        for rank, doc in enumerate(result_list, start=1):
            # Use URL as unique identifier (fallback to title if no URL)
            doc_id = doc.get('url', '') or doc.get('title', '')
            
            if not doc_id:
                continue
            
            # Initialize if first time seeing this document
            if doc_id not in scores:
                scores[doc_id] = 0.0
                doc_map[doc_id] = doc
            
            # Add RRF score contribution from this ranking
            rrf_score = 1.0 / (k + rank)
            scores[doc_id] += rrf_score
    
    # Sort by RRF score
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    # Build merged results with RRF scores
    merged = []
    for doc_id, rrf_score in sorted_items:
        doc = doc_map[doc_id].copy()
        doc['rrf_score'] = rrf_score
        merged.append(doc)
    
    return merged


def hybrid_search(
    query: str,
    k: int = 20,
    domain_hint: Optional[str] = None,
    use_vector: bool = True,
    use_fts: bool = True,
    use_fuzzy: bool = True,
    fuzzy_threshold: int = 70
) -> List[Dict[str, Any]]:
    """
    Hybrid search combining vector, keyword, and fuzzy matching.
    
    Pipeline:
    1. Run multiple search methods in parallel (conceptually)
    2. Merge results using Reciprocal Rank Fusion
    3. Return top-k merged results
    
    Args:
        query: User query
        k: Number of final results to return
        domain_hint: Optional agency domain filter
        use_vector: Enable vector search (semantic)
        use_fts: Enable Full-Text Search (keyword)
        use_fuzzy: Enable fuzzy matching (typo-tolerant)
        fuzzy_threshold: Minimum fuzzy match score (0-100)
        
    Returns:
        Top-k grants ranked by hybrid score
        
    Example:
        >>> results = hybrid_search("AI grants vinnova", k=10)
        >>> print(f"Found {len(results)} grants")
        >>> print(f"Top result: {results[0]['title']}")
    """
    
    print(f"\n{'='*80}")
    print(f"🔍 HYBRID SEARCH: {query}")
    print(f"{'='*80}")
    
    result_lists = []
    
    # 1. Vector search (semantic similarity)
    if use_vector:
        print("⚡ Running vector search...")
        vector_results = search_calls_pg_improved(
            query=query,
            top_k=k * 3,  # Get more candidates for merging
            domain_hint=domain_hint
        )
        if vector_results:
            result_lists.append(vector_results)
            print(f"   ✅ Vector: {len(vector_results)} results")
    
    # 2. Keyword search (Full-Text Search)
    if use_fts:
        print("⚡ Running FTS search...")
        try:
            fts_results = keyword_search_fts(
                query=query,
                top_k=k * 3,
                domain_hint=domain_hint
            )
            if fts_results:
                result_lists.append(fts_results)
                print(f"   ✅ FTS: {len(fts_results)} results")
        except Exception as e:
            print(f"   ⚠️ FTS search failed (likely no search_vector column): {e}")
            print(f"   💡 Run migration to add FTS support")
    
    # 3. Fuzzy matching (typo tolerance)
    if use_fuzzy:
        print("⚡ Running fuzzy search...")
        fuzzy_results = fuzzy_title_search(
            query=query,
            threshold=fuzzy_threshold,
            top_k=k * 2,
            domain_hint=domain_hint
        )
        if fuzzy_results:
            result_lists.append(fuzzy_results)
            print(f"   ✅ Fuzzy: {len(fuzzy_results)} results")
    
    # Check if we have any results
    if not result_lists:
        print("⚠️ No results from any search method")
        return []
    
    print(f"\n🔗 Merging {len(result_lists)} result lists with RRF...")
    
    # 4. Merge with Reciprocal Rank Fusion
    merged = reciprocal_rank_fusion(result_lists, k=60)
    
    # 5. Apply deadline filtering (remove expired grants)
    today = date.today()
    active_grants = []
    expired_count = 0
    
    for grant in merged:
        deadline_str = grant.get('deadline')
        
        # If no deadline, keep it
        if not deadline_str or deadline_str == 'Ej angiven':
            active_grants.append(grant)
            continue
        
        # Parse deadline
        try:
            if isinstance(deadline_str, str):
                deadline_date = datetime.strptime(deadline_str[:10], '%Y-%m-%d').date()
            elif isinstance(deadline_str, (datetime, date)):
                deadline_date = deadline_str if isinstance(deadline_str, date) else deadline_str.date()
            else:
                active_grants.append(grant)
                continue
            
            # Check if active
            if deadline_date >= today:
                active_grants.append(grant)
            else:
                expired_count += 1
        
        except (ValueError, TypeError, AttributeError):
            # Can't parse, keep it
            active_grants.append(grant)
    
    if expired_count > 0:
        print(f"🧹 Filtered out {expired_count} expired grants")
    
    # 6. Return top-k
    final_results = active_grants[:k]
    
    print(f"\n✅ HYBRID SEARCH COMPLETE: {len(final_results)} grants")
    print(f"{'='*80}\n")
    
    # Show top 5 for debugging
    if final_results:
        print("📊 Top 5 results:")
        for i, r in enumerate(final_results[:5], 1):
            print(f"  {i}. [{r.get('source')}] {r.get('title', '')[:70]}")
            print(f"     RRF score: {r.get('rrf_score', 0):.4f}")
    
    return final_results