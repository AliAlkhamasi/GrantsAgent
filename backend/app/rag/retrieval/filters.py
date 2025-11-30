"""
Filter Module

Handles topic-based filtering and relevance scoring for grant search results.
"""

import re
from typing import List, Dict, Any


def calculate_topic_relevance(
    call: Dict[str, Any], 
    topic_variants: List[str],
    include_description: bool = False
) -> tuple[int, str]:
    """
    Beräknar topic-relevans för en call med två nivåer:
    
    Args:
        call: Grant data
        topic_variants: Lista med topic-ord och synonymer att matcha
        include_description: Om True, matcha även i description (för balanced/loose modes)
    
    Returns:
        (relevance_score, match_source)
        - score: 2 = stark match (titel), 1 = svag match (tags/description), 0 = ingen match
        - match_source: beskrivning av var matchen hittades (för logging)
    """
    title = (call.get('title') or '').lower()
    tags = call.get('taxonomy_tags') or []
    
    # Normalisera tags till sträng
    if isinstance(tags, str):
        tags_text = tags.lower()
    else:
        tags_text = ' '.join(tags).lower() if tags else ''
    
    # 1) Riktiga mailadresser
    email_pattern = r'\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b'
    title = re.sub(email_pattern, ' ', title, flags=re.IGNORECASE)
    tags_text = re.sub(email_pattern, ' ', tags_text, flags=re.IGNORECASE)
    
    # 2) "Spaced email"-varianter (m ai l, e-m ai l, etc.)
    spaced_email_patterns = [
        r'\bm\s+ai\s+l\b',                          
        r'\be\s*-?\s*m\s+ai\s+l\b',                 
        r'@.*?\..*?\b',                             
    ]
    for pattern in spaced_email_patterns:
        title = re.sub(pattern, ' ', title, flags=re.IGNORECASE)
        tags_text = re.sub(pattern, ' ', tags_text, flags=re.IGNORECASE)
    
    # Description (only if explicitly requested, for balanced/loose modes)
    desc_text = ''
    if include_description:
        desc_raw = (call.get('description') or '').lower()
        # Apply same email cleaning
        desc_text = re.sub(email_pattern, ' ', desc_raw, flags=re.IGNORECASE)
        for pattern in spaced_email_patterns:
            desc_text = re.sub(pattern, ' ', desc_text, flags=re.IGNORECASE)
    
    # Nivå 1: STARK match (titel)
    for variant in topic_variants:
        v = variant.lower()
        
        if v == 'ai':
            # Striktare AI-matching (inte del av mail)
            ai_patterns = [
                r'\bai\b(?!\s*@)',  # "ai" som eget ord, inte före "@"
                r'\bai[- ]',        # "ai-" / "ai "
                r'[- ]ai\b',        # "-ai" / " ai"
            ]
            if any(re.search(p, title) for p in ai_patterns):
                return (2, "title:'ai'")
        else:
            # Normal matching för andra topics
            pattern = r'\b' + re.escape(v) + r'\b'
            try:
                if re.search(pattern, title):
                    return (2, f"title:'{variant}'")
            except re.error:
                continue
    
    # Nivå 2: SVAG match (tags + optionally description)
    for variant in topic_variants:
        v = variant.lower()
        
        if v == 'ai':
            # Samma strikta matching för tags/description
            ai_patterns = [
                r'\bai\b(?!\s*@)',
                r'\bai[- ]',
                r'[- ]ai\b',
            ]
            if any(re.search(p, tags_text) for p in ai_patterns):
                return (1, "tags:'ai'")
            if include_description and desc_text:
                if any(re.search(p, desc_text) for p in ai_patterns):
                    return (1, "description:'ai'")
        else:
            pattern = r'\b' + re.escape(v) + r'\b'
            try:
                if re.search(pattern, tags_text):
                    return (1, f"tags:'{variant}'")
                if include_description and desc_text and re.search(pattern, desc_text):
                    return (1, f"description:'{variant}'")
            except re.error:
                continue
    
    return (0, "no_match")


def get_filter_mode_for_intent(intent: str, topic_words: List[str]) -> str:
    """
    Väljer lämplig filter-mode baserat på intent och topic.
    
    Args:
        intent: Query intent type
        topic_words: Extracted topic words
    
    Returns:
        - "strict": endast starka matcher (score >= 2)
        - "balanced": starka + selektiva svaga matcher
        - "loose": alla matcher (score >= 1)
    """
    # Breda topics som tenderar att ge mycket brus
    broad_topics = {'ai', 'digitalisering', 'hållbarhet', 'innovation', 'digital'}
    has_broad_topic = any(t in broad_topics for t in topic_words)
    
    if intent == "category_list":
        # "visa fler AI-utlysningar" → strict för fokuserade resultat
        return "strict" if has_broad_topic else "balanced"
    
    elif intent == "find_calls_for_idea":
        # "jag vill utveckla en AI-lösning" → balanced (lite bredare tolkning OK)
        return "balanced"
    
    else:
        # Default för andra intents
        return "loose"


def apply_topic_filter(
    calls: List[Dict[str, Any]],
    topic_words: List[str],
    mode: str = "strict"
) -> List[Dict[str, Any]]:
    """
    Applicerar topic-filter med två-nivåers matchning.
    
    Args:
        calls: Lista av calls att filtrera
        topic_words: Topic-ord att matcha
        mode: "strict", "balanced", eller "loose"
    
    Returns:
        Filtrerade calls med '_match_info' metadata
    """
    if not topic_words:
        return calls
    
    # Strict = endast titel/tags, Balanced/Loose = även beskrivning
    include_desc = (mode != "strict")
    
    filtered_results: List[Dict[str, Any]] = []
    
    for call in calls:
        # Beräkna relevans för varje topic
        max_score = 0
        best_source = "no_match"
        
        for topic in topic_words:
            # GPT-4o already provides expanded topics/synonyms in topic_words
            # No need for additional synonym expansion
            topic_variants = [topic]
            score, source = calculate_topic_relevance(
                call, 
                topic_variants,
                include_description=include_desc  # Använd description i balanced/loose
            )
            
            if score > max_score:
                max_score = score
                best_source = source
        
        # Applicera filter baserat på mode
        should_include = False
        
        if mode == "strict":
            # Endast starka matcher (titel)
            should_include = (max_score >= 2)
        
        elif mode == "balanced":
            if max_score >= 2:
                # Starka matcher: alltid med
                should_include = True
            elif max_score == 1:
                # Svaga matcher: kräver bra embedding rank
                embedding_rank = call.get('rank', 999)
                
                # striktare för description-matcher
                # Tags: rank <= 10 (som tidigare)
                # Description: rank <= 5 (striktare - måste vara topp-rankad)
                if 'description:' in best_source:
                    should_include = (embedding_rank <= 5)
                    if should_include:
                        best_source += " (description_top_ranked)"
                else:
                    # Tags eller annat
                    should_include = False
        
        elif mode == "loose":
            # Alla matcher (både starka och svaga)
            should_include = (max_score >= 1)
        
        # 🔍 DEBUG 4: Log AI grants specifically
        title = call.get('title', '').lower()
        if 'ai' in title or 'artificial' in title:
            print(f"\n[🔍 AI GRANT DEBUG]")
            print(f"  Title: {call.get('title', '')[:70]}")
            print(f"  Max score: {max_score}, Source: {best_source}")
            print(f"  Mode: {mode}, Should include: {should_include}")
            if mode == "balanced" and max_score == 1:
                print(f"  Embedding rank: {call.get('rank', 999)}")
        
        if should_include:
            call['_match_info'] = {
                'score': max_score,
                'source': best_source,
                'mode': mode
            }
            filtered_results.append(call)
    
    return filtered_results


def log_topic_filter_results(
    original_count: int,
    filtered_calls: List[Dict[str, Any]],
    topic_words: List[str],
    mode: str
):
    """
    Loggar topic-filter resultat på ett tydligt och icke-vilseledande sätt.
    
    Args:
        original_count: Number of calls before filtering
        filtered_calls: Filtered calls with match info
        topic_words: Topics used for filtering
        mode: Filter mode used
    """
    strong_matches = [c for c in filtered_calls if c.get('_match_info', {}).get('score') == 2]
    weak_matches = [c for c in filtered_calls if c.get('_match_info', {}).get('score') == 1]
    
    print(f"\n{'='*80}")
    print(f"🎯 TOPIC FILTER RESULTS")
    print(f"{'='*80}")
    print(f"Topics: {', '.join(topic_words)}")
    print(f"Mode: {mode}")
    print(f"Original calls: {original_count}")
    print(f"After filtering: {len(filtered_calls)} ({len(strong_matches)} strong, {len(weak_matches)} weak)")
    print(f"{'='*80}")
    
    # Visa exempel på matcher
    if filtered_calls:
        print(f"\n📋 Sample matches (first 5):")
        for i, call in enumerate(filtered_calls[:5], 1):
            match_info = call.get('_match_info', {})
            title = call.get('title', '')[:60]
            score = match_info.get('score', 0)
            source = call.get('_match_info', {}).get('source', 'unknown')
            
            score_label = "🟢 STRONG" if score == 2 else "🟡 WEAK"
            print(f"  {i}. {score_label} | {source}")
            print(f"     {title}...")
    
    print(f"{'='*80}\n")