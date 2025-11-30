"""
Intelligent Query Understanding Module 

Uses GPT-4o-mini for complete query understanding, replacing ALL hardcoded patterns:
- Language detection (
- Topic extraction 
- Agency detection 
- Intent classification (semantic understanding)
- Search term generation 

"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import json
import os
from app.core.cache import get_cached_query_understanding, save_query_understanding

# OpenAI client - can be mocked for testing
def get_openai_client():
    """Get OpenAI client - extracted for testability."""
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


QUERY_UNDERSTANDING_PROMPT = """You are analyzing a user query about research grants and funding calls in Sweden/Europe.

ANALYZE THIS QUERY:
"{query}"

Return a JSON object with complete understanding:

{{
  "language": "sv" or "en",
  
  "intent": "find_grants" | "eligibility" | "application_process" | "deadline" | "budget" | "reporting" | "general_info",
  
  "topics": [
    "Main topics/domains mentioned (e.g., 'ai', 'sustainability', 'digitalization', 'health', 'energy')"
  ],
  
  "agencies": [
    "Funding agencies mentioned (e.g., 'vinnova', 'energimyndigheten', 'formas', 'horizon', 'forte')"
  ],
  
  "temporal_constraint": {{
    "type": "deadline_before" | "deadline_after" | "open_now" | null,
    "date": "YYYY-MM-DD" or null,
    "description": "e.g., 'before end of year', 'open now'"
  }},
  
  "geographic_scope": ["sweden", "europe", "international", "specific_region"] or null,
  
  "query_type": "specific" | "broad" | "exploratory",
  
  "key_concepts": [
    "3-5 most important concepts from query"
  ],
  
  "search_terms": [
    "Optimized terms for semantic search - include Swedish and English variants, synonyms. Max 10 terms!"
  ],
  
  "topic_specificity": "broad" | "specific",
  
  "recommended_filter_mode": "strict" | "balanced" | "loose",
  
  "filters": {{
    "must_include": ["terms that MUST appear in results"],
    "should_include": ["terms that improve relevance"],
    "exclude": ["terms to avoid"]
  }},
  
  "confidence": 0.0-1.0,
  
  "clarification_needed": true/false,
  "clarification_questions": ["questions to ask user if query is too vague"]
}}

CRITICAL RULES:
1. Language detection: Detect from the ACTUAL query text, not what they're asking about
   - "vilka ai utlysningar" → "sv" (Swedish query)
   - "what ai grants" → "en" (English query)

2. Topics: Extract broadly and include related concepts
   - "AI robotics" → ["ai", "robotics", "automation", "machine learning"]
   - "hållbarhet" → ["sustainability", "climate", "environment", "green transition"]

3. Agencies: Only include if explicitly mentioned or strongly implied
   - "Vinnova AI grants" → ["vinnova"]
   - "AI grants" → [] (no agency mentioned)

4. Search terms: Generate rich set for semantic search (MAX 10 TERMS!)
   - Include Swedish + English variants
   - Include synonyms and related terms
   - Include acronyms and full forms (e.g., "AI" + "artificial intelligence")
   - IMPORTANT: Keep it to max 10 terms - quality over quantity!

5. Confidence:
   - High (0.8-1.0): Clear, specific query
   - Medium (0.5-0.8): Understandable but could be clearer
   - Low (<0.5): Vague, ambiguous, needs clarification

6. Topic specificity:
   - "broad": Very general topics (e.g., "AI", "sustainability", "digitalization", "health", "innovation")
   - "specific": Narrow or compound topics (e.g., "quantum computing for drug discovery")

7. Recommended filter mode (BUZZWORD-AWARE):
   
   Use "strict" when the topic is a NICHE technical area where the topic MUST be primary focus:
   - Examples: "AI", "quantum computing", "blockchain", "cybersecurity", "robotics"
   - Rule: Topic should be visible in the TITLE (not just mentioned in passing)
   - Why: These terms are specific enough that if they're in the title, it's the main focus
   
   Use "balanced" for BROAD or BUZZWORD topics that appear in many contexts:
   - Examples: "sustainability", "hållbarhet", "digitalization", "digitalisering", "innovation", "health", "technology"
   - Rule: Topic can be in title OR as a major theme in description
   - Why: These terms appear in 50%+ of grants as secondary mentions. Strict would return too many results.
   
   Use "loose" for very exploratory or open-ended queries:
   - User wants a wide range of related results
   - Query is vague or very broad

8. Intent classification:
   - "find_grants": Looking for specific funding opportunities
   - "eligibility": Asking who can apply
   - "application_process": Asking how to apply
   - "deadline": Asking about deadlines
   - "budget": Asking about funding amounts
   - "reporting": Asking about reporting requirements

EXAMPLES:

Query: "vilka ai utlysningar finns hos vinnova?"
→ language: "sv", topics: ["ai"], agencies: ["vinnova"], intent: "find_grants", topic_specificity: "broad", recommended_filter_mode: "strict"

Query: "sustainability grants europe"
→ language: "en", topics: ["sustainability"], geographic_scope: ["europe"], intent: "find_grants", topic_specificity: "broad", recommended_filter_mode: "balanced"

Query: "quantum computing for drug discovery funding"
→ language: "en", topics: ["quantum computing", "drug discovery"], topic_specificity: "specific", recommended_filter_mode: "balanced"

Query: "när stänger den?"
→ language: "sv", intent: "deadline", query_type: "specific", confidence: 0.4, clarification_needed: true

Query: "hållbara energilösningar"
→ language: "sv", topics: ["sustainability", "energy"], intent: "find_grants", topic_specificity: "broad", recommended_filter_mode: "balanced"

IMPORTANT: Return ONLY valid JSON, no markdown, no extra text."""


def understand_query_with_gpt4o(query: str) -> Dict[str, Any]:
    """
    Complete query understanding using GPT-4o-mini WITH REDIS CACHE.
    
    NEW in v2.0:
    - ML understanding cache (Steg 3)
    - Buzzword-aware filter recommendations
    - Search terms truncation (max 10)
    
    Replaces:
    - detect_language() - No more hardcoded swedish_patterns!
    - extract_topic_words() - No more stop word scoring!
    - detect_agency_from_domain() - No more DOMAIN_TO_SOURCE!
    - expand_query_with_synonyms() - No more SYNONYM_MAP!
    - guess_tags_from_query() - Semantic understanding!
    
    Args:
        query: Raw user query (can have typos, be vague, etc.)
        
    Returns:
        Complete query understanding as structured JSON
        
    Example:
        >>> result = understand_query_with_gpt4o("vikowla ai ultysingar hos vimnowa")
        >>> print(result["topics"])
        ['ai', 'artificial intelligence', 'machine learning']
        >>> print(result["agencies"])
        ['vinnova']
    """
    
    cached = get_cached_query_understanding(query)
    if cached:
        print("⚡ ML UNDERSTANDING CACHE HIT")
        return cached
    
    # Format prompt with query
    prompt = QUERY_UNDERSTANDING_PROMPT.format(query=query)
    
    try:
        # Get OpenAI client (can be mocked for testing)
        openai_client = get_openai_client()
        
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"},
            max_tokens=600
        )
        
        result = json.loads(completion.choices[0].message.content)
        
        
        # Validate language
        allowed_languages = {"sv", "en"}
        if result.get("language") not in allowed_languages:
            print(f"⚠️ Invalid language '{result.get('language')}', defaulting to 'sv'")
            result["language"] = "sv"
        
        # Validate intent
        allowed_intents = {
            "find_grants", "eligibility", "application_process", 
            "deadline", "budget", "reporting", "general_info"
        }
        if result.get("intent") not in allowed_intents:
            print(f"⚠️ Invalid intent '{result.get('intent')}', defaulting to 'find_grants'")
            result["intent"] = "find_grants"
        
        # Validate filter mode
        allowed_filter_modes = {"strict", "balanced", "loose"}
        if result.get("recommended_filter_mode") not in allowed_filter_modes:
            print(f"⚠️ Invalid filter mode '{result.get('recommended_filter_mode')}', defaulting to 'balanced'")
            result["recommended_filter_mode"] = "balanced"
        
        # Validate query type
        allowed_query_types = {"specific", "broad", "exploratory"}
        if result.get("query_type") not in allowed_query_types:
            print(f"⚠️ Invalid query type '{result.get('query_type')}', defaulting to 'broad'")
            result["query_type"] = "broad"
        
        # Validate topic specificity
        allowed_specificity = {"broad", "specific"}
        if result.get("topic_specificity") not in allowed_specificity:
            print(f"⚠️ Invalid topic specificity '{result.get('topic_specificity')}', defaulting to 'broad'")
            result["topic_specificity"] = "broad"
        
        # Validate confidence is between 0 and 1
        confidence = result.get("confidence", 0.5)
        if not isinstance(confidence, (int, float)) or not (0 <= confidence <= 1):
            print(f"⚠️ Invalid confidence '{confidence}', defaulting to 0.5")
            result["confidence"] = 0.5
        
        search_terms = result.get("search_terms", [query])
        if len(search_terms) > 10:
            print(f"⚠️ Truncating {len(search_terms)} search terms to top 10")
            search_terms = search_terms[:10]
        result["search_terms"] = search_terms
        
        # Ensure all required fields exist
        result.setdefault("language", "sv")
        result.setdefault("intent", "find_grants")
        result.setdefault("topics", [])
        result.setdefault("agencies", [])
        result.setdefault("temporal_constraint", None)
        result.setdefault("geographic_scope", None)
        result.setdefault("query_type", "broad")
        result.setdefault("key_concepts", [])
        result.setdefault("search_terms", [query])
        result.setdefault("topic_specificity", "broad")
        result.setdefault("recommended_filter_mode", "balanced")
        result.setdefault("filters", {"must_include": [], "should_include": [], "exclude": []})
        result.setdefault("confidence", 0.5)
        result.setdefault("clarification_needed", False)
        result.setdefault("clarification_questions", [])
        
        # Log understanding
        print(f"\n{'='*80}")
        print(f"🧠 INTELLIGENT QUERY UNDERSTANDING")
        print(f"{'='*80}")
        print(f"📝 Query: {query}")
        print(f"🌍 Language: {result['language']}")
        print(f"🎯 Intent: {result['intent']}")
        print(f"📌 Topics: {', '.join(result['topics']) if result['topics'] else 'None'}")
        print(f"🏢 Agencies: {', '.join(result['agencies']) if result['agencies'] else 'None'}")
        if result['search_terms']:
            terms_preview = ', '.join(result['search_terms'][:3])
            if len(result['search_terms']) > 3:
                terms_preview += f" (+{len(result['search_terms'])-3} more)"
            print(f"🔍 Search terms: {terms_preview}")
        print(f"📊 Query type: {result['query_type']}")
        print(f"🎚️ Topic specificity: {result.get('topic_specificity', 'unknown')}")
        print(f"🎯 Recommended filter: {result.get('recommended_filter_mode', 'balanced')}")
        print(f"✅ Confidence: {result['confidence']:.2f}")
        if result['clarification_needed']:
            print(f"❓ Needs clarification: {result['clarification_questions']}")
        print(f"{'='*80}\n")
        
        # save to cache
        save_query_understanding(query, result)
        
        return result
    
    except Exception as e:
        print(f"⚠️ Intelligent query understanding failed: {e}")
        print(f"   Falling back to basic parsing...")
        
        # Fallback: basic understanding 
        return {
            "language": "sv",
            "intent": "find_grants",
            "topics": [],
            "agencies": [],
            "temporal_constraint": None,
            "geographic_scope": None,
            "query_type": "broad",
            "key_concepts": [query],
            "search_terms": [query],
            "topic_specificity": "broad",
            "recommended_filter_mode": "balanced",
            "filters": {"must_include": [], "should_include": [], "exclude": []},
            "confidence": 0.3,
            "clarification_needed": False,
            "clarification_questions": []
        }


def get_domain_hint_from_understanding(understanding: Dict[str, Any]) -> Optional[str]:
    """
    Converts GPT-4o agency understanding to domain_hint for backward compatibility.
    
    NOTE: This mapping is CONFIGURATION, not heuristics!
    It's a lookup table of known agency domains - perfectly fine to be hardcoded.
    Unlike patterns/synonyms/stop-words, this is stable infrastructure config.
    
    Args:
        understanding: Result from understand_query_with_gpt4o()
        
    Returns:
        Domain hint string (e.g., "vinnova.se") or None
    """
    agencies = understanding.get("agencies", [])
    
    if not agencies:
        return None
    
    agency_to_domain = {
        "vinnova": "vinnova.se",
        "energimyndigheten": "energimyndigheten.se",
        "formas": "formas.se",
        "forte": "forte.se",
        "vr": "vr.se",
        "vetenskapsrådet": "vr.se",
        "horizon": "ec.europa.eu",
        "horizon europe": "ec.europa.eu",
        "tillväxtverket": "tillvaxtverket.se",
        "tillvaxtverket": "tillvaxtverket.se",
        "ssf": "strategiska.se",
        "strategiska": "strategiska.se",
        "msb": "msb.se"
    }
    
    # Return first matched agency
    for agency in agencies:
        agency_lower = agency.lower()
        if agency_lower in agency_to_domain:
            domain = agency_to_domain[agency_lower]
            print(f"🏢 Mapped agency '{agency}' → domain '{domain}'")
            return domain
    
    # No match found
    print(f"⚠️ Unknown agency: {agencies[0]}, using None")
    return None


def should_apply_topic_filter(understanding: Dict[str, Any]) -> bool:
    """
    Decides if topic filtering should be applied based on query understanding.
    
    NEW in v2.0: Intent-aware filtering!
    - Skips topic filter for deadline/budget/eligibility intents
    
    Args:
        understanding: Result from understand_query_with_gpt4o()
        
    Returns:
        True if topic filter should be applied
    """
    intent = understanding.get("intent")
    non_search_intents = {"deadline", "budget", "eligibility", "application_process", "reporting"}
    
    if intent in non_search_intents:
        print(f"⏭️ Skipping topic filter for intent='{intent}' (not a search query)")
        return False
    
    # Apply filter if:
    # 1. We have clear topics
    # 2. Query is specific (not exploratory)
    # 3. Confidence is reasonable
    
    has_topics = len(understanding.get("topics", [])) > 0
    is_specific = understanding.get("query_type") in ["specific", "broad"]
    has_confidence = understanding.get("confidence", 0) > 0.4
    
    should_filter = has_topics and is_specific and has_confidence
    
    if should_filter:
        print(f"✅ Topic filter will be applied (topics={understanding.get('topics')})")
    else:
        print(f"⏭️ Skipping topic filter (topics={understanding.get('topics')}, type={understanding.get('query_type')}, conf={understanding.get('confidence', 0):.2f})")
    
    return should_filter


def get_filter_mode_from_understanding(understanding: Dict[str, Any]) -> str:
    """
    Uses ML understanding to decide filter mode.
    
    🧠 NO HARDCODED PATTERNS - GPT-4o decides based on:
    - Topic specificity (broad vs specific)
    - Query type (specific vs exploratory)  
    - Confidence level
    - BUZZWORD AWARENESS (NEW in v2.0!)
    
    This replaces get_filter_mode_for_intent() which had hardcoded topic lists!
    
    Args:
        understanding: Result from understand_query_with_gpt4o()
        
    Returns:
        Filter mode: "strict" | "balanced" | "loose"
    """
    recommended = understanding.get("recommended_filter_mode", "balanced")
    
    # Log reasoning for transparency
    specificity = understanding.get("topic_specificity", "unknown")
    topics = understanding.get("topics", [])
    confidence = understanding.get("confidence", 0)
    
    print(f"\n🎯 ML FILTER MODE DECISION")
    print(f"   Topics: {topics}")
    print(f"   Specificity: {specificity}")
    print(f"   Confidence: {confidence:.2f}")
    print(f"   → Recommended: {recommended}")
    
    return recommended