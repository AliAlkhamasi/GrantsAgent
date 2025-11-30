"""
Spell Correction Module (WITH REDIS CACHE)

Uses GPT-4o-mini to correct spelling errors in user queries before processing.
Handles Swedish and English typos, misspellings, and OCR errors.
"""

from typing import Tuple
from openai import OpenAI
from app.core.cache import get_cached_spell_correction, save_spell_correction

# OpenAI client for spell correction
openai_client = OpenAI()


def correct_spelling(query: str) -> Tuple[str, bool]:
    """
    Corrects spelling errors in user query using GPT-4o-mini WITH REDIS CACHE.
    
    Handles:
    - Swedish/English typos: "vikowla" → "vilka", "ultysingar" → "utlysningar"
    - OCR errors: "rn" → "m", "l" → "I"
    - Misspellings while preserving technical terms (AI, ML, Vinnova, etc.)
    
    Args:
        query: Original user query (potentially with typos)
        
    Returns:
        Tuple of (corrected_query, was_corrected)
        - corrected_query: Spelling-corrected version
        - was_corrected: True if any corrections were made
        
    Examples:
        >>> correct_spelling("vikowla ai ultysingar fins")
        ("vilka ai utlysningar finns", True)
        
        >>> correct_spelling("what grants are available for AI?")
        ("what grants are available for AI?", False)
    """
    
    # 🔍 CHECK CACHE FIRST
    cached = get_cached_spell_correction(query)
    if cached:
        return cached  # ⚡ CACHE HIT! (saved ~200ms)
    
    # Skip correction for very short queries (likely already correct)
    if len(query.strip()) < 3:
        corrected = query
        was_corrected = False
        # Cache even short queries to avoid repeated checks
        save_spell_correction(query, corrected, was_corrected)
        return corrected, was_corrected
    
    prompt = f"""Fix spelling and typos in this query about research GRANTS and FUNDING CALLS.

CRITICAL CONTEXT:
- "utlysningar" = grants/calls (KEEP THIS WORD!)
- "ansökningar" = applications (WRONG for grant search)
- If user wrote "ultysingar" → correct to "utlysningar"

RULES:
1. Correct Swedish/English spelling errors
2. Keep technical terms: AI, ML, IoT, Vinnova, etc.
3. Keep grant terminology: "utlysningar" not "ansökningar"
4. If query is already correct, return unchanged
5. Only fix typos - don't rephrase

Query: {query}

Corrected query:"""
    
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # Low temperature for consistent corrections
            max_tokens=150
        )
        
        corrected = completion.choices[0].message.content.strip()
        
        # Remove any quotes if GPT added them
        corrected = corrected.strip('"').strip("'")
        
        # Check if correction was made
        was_corrected = (corrected.lower() != query.strip().lower())
        
        if was_corrected:
            print(f"🔧 Spelling corrected: '{query}' → '{corrected}'")
        else:
            print(f"✅ Query already correct: '{query}'")
        
        # 💾 SAVE TO CACHE (24h TTL)
        save_spell_correction(query, corrected, was_corrected)
        
        return corrected, was_corrected
    
    except Exception as e:
        print(f"⚠️ Spell correction failed: {e}")
        
        # Fallback: return original query
        corrected = query
        was_corrected = False
        
        # Cache the failure to avoid repeated API calls on errors
        save_spell_correction(query, corrected, was_corrected)
        
        return corrected, was_corrected


def correct_spelling_with_confidence(query: str) -> Tuple[str, bool, float]:
    """
    Extended version that also returns confidence score.
    
    Returns:
        Tuple of (corrected_query, was_corrected, confidence)
        - confidence: 0.0-1.0, how confident the correction is
    """
    
    prompt = f"""Fix spelling and typos in this query about research grants.

Return JSON with:
{{
  "corrected": "corrected query here",
  "confidence": 0.0-1.0 (how confident you are in the correction),
  "changes": ["list of what was changed"]
}}

RULES:
- Keep technical terms: AI, ML, Vinnova, etc.
- Only fix obvious typos
- If already correct: confidence = 1.0, changes = []

Query: {query}"""
    
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
            response_format={"type": "json_object"}
        )
        
        import json
        result = json.loads(completion.choices[0].message.content)
        
        corrected = result.get("corrected", query).strip().strip('"').strip("'")
        confidence = result.get("confidence", 0.5)
        changes = result.get("changes", [])
        
        was_corrected = (corrected.lower() != query.strip().lower())
        
        if was_corrected:
            print(f"🔧 Spelling corrected (confidence={confidence:.2f}): '{query}' → '{corrected}'")
            if changes:
                print(f"   Changes: {', '.join(changes)}")
        
        return corrected, was_corrected, confidence
    
    except Exception as e:
        print(f"⚠️ Spell correction with confidence failed: {e}")
        return query, False, 0.0