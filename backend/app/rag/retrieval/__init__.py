"""
Retrieval Module

Handles grant search, filtering, and context building.
"""

from .vector_search import (
    search_calls_pg_improved,
    fetch_calls_by_urls,
    get_fused_query_vector,
    fuse_query_embeddings,
    translate_query_cross_language
)
from .filters import (
    apply_topic_filter,
    calculate_topic_relevance,
    get_filter_mode_for_intent,
    log_topic_filter_results
)
from .context_builder import (
    build_rich_context_v2,
    extract_metadata_from_sections
)

__all__ = [
    'search_calls_pg_improved',
    'fetch_calls_by_urls',
    'get_fused_query_vector',
    'fuse_query_embeddings',
    'translate_query_cross_language',
    'apply_topic_filter',
    'calculate_topic_relevance',
    'get_filter_mode_for_intent',
    'log_topic_filter_results',
    'build_rich_context_v2',
    'extract_metadata_from_sections'
]