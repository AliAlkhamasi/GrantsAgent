"""
Query Processing Module

Handles all query understanding and preprocessing.
"""

from .followup import detect_followup_with_gpt4o
from .spell_correction import correct_spelling

from .intelligent_understanding import (
    understand_query_with_gpt4o,
    get_domain_hint_from_understanding,
    should_apply_topic_filter,
    get_filter_mode_from_understanding
)

__all__ = [
    'detect_followup_with_gpt4o',
    'correct_spelling',
    'understand_query_with_gpt4o',
    'get_domain_hint_from_understanding',
    'should_apply_topic_filter',
    'get_filter_mode_from_understanding',
]