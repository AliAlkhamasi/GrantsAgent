"""
Constants and Query Analysis Functions

Contains intent hints and query classification functions.
"""

import re


# Intent hints for different query types
INTENT_HINTS = {
    "application_process": "Fokusera på konkreta steg i ansökningsprocessen.",
    "consortium_requirements": "Fokusera på konsortiekrav, roller, medfinansiering.",
    "find_calls_for_idea": "Lista relevanta utlysningar med titlar och deadlines.",
    "eligibility": "Fokusera på 'Vem kan söka' och behörighetskrav.",
    "reporting": "Fokusera på rapporteringsprocess och dokument.",
    "general": "Ge ett informativt svar med källor.",
}


def is_category_query(query: str) -> bool:
    """
    Detekterar breda kategorifrågor som:
    'vilka utlysningar...', 'what grants...', 'any funding calls...'
    
    Viktigt: vi använder bara FRÅGEFORM + ord som 'utlysningar/bidrag/grants',
    inte hårdkodade ämnesord (AI, hälsa, energi etc).
    
    Args:
        query: User query
        
    Returns:
        True if broad category query, False otherwise
    """
    q = query.lower().strip()

    # Exkludera uppföljningsfrågor om detaljer
    exclusion = [
        "deadline", "när", "when",
        "vem kan", "who can", "eligibility", "behörighet",
        "hur ansöker", "how to apply", "budget"
    ]
    if any(x in q for x in exclusion):
        return False

    has_call_word = any(
        w in q
        for w in [
            "utlysning", "utlysningar",
            "bidrag", "grant", "grants",
            "funding", "finansiering",
            "calls", "call",
        ]
    )

    has_question_word = any(
        w in q
        for w in [
            "vilka", "vilken", "vilket",
            "what", "which",
            "any", "finns", "finns det",
            "available", "are there",
        ]
    )
    
    # Implicit list queries: "flera/fler/more/other" + call word
    # Examples: "flera ai utlysningar?", "more ai grants?", "other funding?"
    has_list_indicator = any(
        w in q
        for w in [
            "flera", "fler", "mer",  # Swedish
            "more", "other", "another",  # English
        ]
    )
    
    # Ultra-short queries that end with "?" and just have call word
    # Examples: "ai utlysningar?", "ai bidrag?", "ai grants?"
    # These are implicitly asking "what/which X are available?"
    is_short_list_query = (
        q.endswith("?") and 
        has_call_word and 
        len(q.split()) <= 3  # Max 3 words (e.g. "ai utlysningar?")
    )

    return (
        (has_call_word and has_question_word) or 
        (has_call_word and has_list_indicator) or
        is_short_list_query
    )


def is_complex_query(query: str) -> bool:
    """
    Detekterar komplexa frågor.
    
    Args:
        query: User query
        
    Returns:
        True if complex query, False otherwise
    """
    indicators = [
        r'\?.*\?',  # Multiple question marks
        r'\b(och|samt)\b.*\?',  # And + question
        r'\b(hur|process|steg|guide)\b',  # How/process words
        r'\b(skillnad|jämför|kontra)\b',  # Comparison words
        lambda q: len(q) > 100,  # Long queries
    ]
    
    q_lower = query.lower()
    score = 0
    
    for ind in indicators:
        if callable(ind):
            if ind(query):
                score += 1
        elif re.search(ind, q_lower):
            score += 1
    
    return score >= 2


def adjust_k_for_query(query: str, base_k: int = 20) -> int:
    """
    Justerar antal resultat baserat på frågetyp.
    
    Args:
        query: User query
        base_k: Base number of results
        
    Returns:
        Adjusted k value
    """
    k = base_k
    
    if is_complex_query(query):
        k = min(k * 2, 40)
        print(f"🧠 Komplex fråga - ökar till k={k}")
    
    if len(query) > 120:
        k = min(k + 5, 40)
    
    q_lower = query.lower()
    if any(w in q_lower for w in ["deadline", "när", "sista", "stänger"]):
        k = min(k + 5, 30)
    if "rapportering" in q_lower or "slutrapport" in q_lower:
        k = min(k + 10, 35)
    
    return k