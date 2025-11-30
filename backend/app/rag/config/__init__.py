"""
Configuration Module

Centralized configuration for GrantsBot.
"""

from .agencies import (
    map_domain_to_source,
    detect_agency_from_domain,
    DOMAIN_TO_SOURCE,
    DOMAIN_ALIASES,
    AGENCY_NAMES
)
from .constants import (
    INTENT_HINTS,
    is_category_query,
    is_complex_query,
    adjust_k_for_query
)

__all__ = [
    'map_domain_to_source',
    'detect_agency_from_domain',
    'DOMAIN_TO_SOURCE',
    'DOMAIN_ALIASES',
    'AGENCY_NAMES',
    'INTENT_HINTS',
    'is_category_query',
    'is_complex_query',
    'adjust_k_for_query'
]