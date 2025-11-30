"""
Reranker Module

Uses cross-encoder models to rerank search results for better precision.
Cross-encoders jointly encode query and document for more accurate relevance scoring.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- Trained on MS MARCO passage ranking dataset
- Fast inference (~10ms per pair)
- Good balance between speed and accuracy
"""

from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder


# Global cross-encoder instance (loaded once at startup)
_reranker_model = None


def get_reranker() -> CrossEncoder:
    """
    Lazy-loads and returns the cross-encoder model.
    
    The model is loaded once and cached for subsequent calls.
    """
    global _reranker_model
    
    if _reranker_model is None:
        print("🧠 Loading cross-encoder reranker model...")
        _reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        print("✅ Reranker model loaded")
    
    return _reranker_model


def rerank_results(
    query: str,
    results: List[Dict[str, Any]],
    top_k: int = 10,
    use_full_text: bool = False
) -> List[Dict[str, Any]]:
    """
    Reranks search results using a cross-encoder for better precision.
    
    Cross-encoders consider query-document interaction more deeply than
    bi-encoders (used in vector search), leading to better ranking accuracy.
    
    Trade-off: More accurate but slower than vector search.
    Use case: Rerank top-N candidates from fast retrieval methods.
    
    Args:
        query: User query
        results: Initial search results (from hybrid search)
        top_k: Number of results to return after reranking
        use_full_text: If True, use full description for reranking (slower but better)
                       If False, use only title + first 500 chars of description
        
    Returns:
        Top-k results reranked by cross-encoder scores
        
    Example:
        >>> candidates = hybrid_search("AI grants", k=50)
        >>> reranked = rerank_results("AI grants", candidates, top_k=10)
        >>> print(f"Top grant: {reranked[0]['title']}")
    """
    
    if not results:
        return []
    
    if len(results) <= top_k:
        print(f"⚠️ Reranking skipped: only {len(results)} results (already <= top_k={top_k})")
        return results
    
    print(f"\n{'='*80}")
    print(f"🎯 RERANKING: {len(results)} candidates → top {top_k}")
    print(f"{'='*80}")
    
    try:
        # Load model
        reranker = get_reranker()
        
        # Prepare query-document pairs
        pairs = []
        for result in results:
            title = result.get('title', '')
            description = result.get('description', '')
            
            # Truncate description if not using full text
            if not use_full_text and description:
                description = description[:500]
            
            # Combine title and description
            doc_text = f"{title}\n{description}".strip()
            
            pairs.append([query, doc_text])
        
        # Score all pairs
        print(f"⚡ Scoring {len(pairs)} query-document pairs...")
        scores = reranker.predict(pairs)
        
        # Add rerank scores to results
        for result, score in zip(results, scores):
            result['rerank_score'] = float(score)
        
        # Sort by rerank score
        reranked = sorted(results, key=lambda x: x.get('rerank_score', 0), reverse=True)
        
        # Log top results
        print(f"\n📊 Top 5 after reranking:")
        for i, r in enumerate(reranked[:5], 1):
            title = r.get('title', 'No title')[:70]
            source = r.get('source', 'unknown')
            rerank_score = r.get('rerank_score', 0)
            
            # Show previous rank if available
            old_rank = results.index(r) + 1 if r in results else '?'
            
            print(f"  {i}. [{source}] {title}")
            print(f"     Score: {rerank_score:.4f} (was rank #{old_rank})")
        
        print(f"\n✅ RERANKING COMPLETE")
        print(f"{'='*80}\n")
        
        return reranked[:top_k]
    
    except Exception as e:
        print(f"⚠️ Reranking failed: {e}")
        print(f"   Falling back to original ranking")
        return results[:top_k]


def rerank_with_explanation(
    query: str,
    results: List[Dict[str, Any]],
    top_k: int = 10
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Reranks results and provides explanation of ranking changes.
    
    Returns:
        Tuple of (reranked_results, explanation_dict)
        
    explanation_dict contains:
        - promoted: List of grants that moved up significantly (>5 positions)
        - demoted: List of grants that moved down significantly (>5 positions)
        - score_distribution: Statistics about rerank scores
    """
    
    if not results:
        return [], {}
    
    # Store original ranks
    for i, result in enumerate(results):
        result['_original_rank'] = i + 1
    
    # Rerank
    reranked = rerank_results(query, results, top_k=len(results))
    
    # Analyze changes
    promoted = []
    demoted = []
    
    for new_rank, result in enumerate(reranked, 1):
        old_rank = result.get('_original_rank', new_rank)
        rank_change = old_rank - new_rank
        
        if rank_change > 5:
            promoted.append({
                'title': result.get('title', '')[:60],
                'old_rank': old_rank,
                'new_rank': new_rank,
                'improvement': rank_change
            })
        elif rank_change < -5:
            demoted.append({
                'title': result.get('title', '')[:60],
                'old_rank': old_rank,
                'new_rank': new_rank,
                'drop': abs(rank_change)
            })
    
    # Score distribution
    scores = [r.get('rerank_score', 0) for r in reranked]
    
    explanation = {
        'promoted': promoted[:5],  # Top 5 biggest improvements
        'demoted': demoted[:5],    # Top 5 biggest drops
        'score_distribution': {
            'mean': sum(scores) / len(scores) if scores else 0,
            'max': max(scores) if scores else 0,
            'min': min(scores) if scores else 0
        }
    }
    
    # Clean up temporary field
    for result in reranked:
        if '_original_rank' in result:
            del result['_original_rank']
    
    return reranked[:top_k], explanation


def batch_rerank(
    queries: List[str],
    results_lists: List[List[Dict[str, Any]]],
    top_k: int = 10
) -> List[List[Dict[str, Any]]]:
    """
    Efficiently reranks multiple query-results pairs.
    
    Useful for batch processing or evaluation.
    
    Args:
        queries: List of queries
        results_lists: List of result lists (one per query)
        top_k: Number of results to return per query
        
    Returns:
        List of reranked result lists
    """
    
    if len(queries) != len(results_lists):
        raise ValueError("Number of queries must match number of result lists")
    
    reranked_lists = []
    
    for i, (query, results) in enumerate(zip(queries, results_lists)):
        print(f"Reranking query {i+1}/{len(queries)}: {query[:50]}...")
        reranked = rerank_results(query, results, top_k=top_k)
        reranked_lists.append(reranked)
    
    return reranked_lists