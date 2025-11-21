from __future__ import annotations

import json
import re
import uuid
from typing import List, Dict, Any, Optional

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from openai import OpenAI

from app.core.cache import get_chat_history, save_chat_history
from app.db.db import get_connection
from app.rag.embeddings import embed
from app.rag.llm import gpt4o_generate_stream
from app.rag.prompt import build_prompt, build_system_prompt
from app.rag.semantic_intent import detect_intent_semantic, is_relevant_query
from app.api.utils import detect_domain_hint

router = APIRouter()

# OpenAI client for GPT-4o follow-up detection
openai_client = OpenAI()

def detect_language(text: str) -> str:
    """
    Detect if text is Swedish or English using linguistic patterns.
    Returns 'sv' for Swedish, 'en' for English.
    
    Method: Uses distinctive Swedish characters (åäö), common Swedish
    digraphs/trigraphs, and domain-specific Swedish words.
    """
    text_lower = text.lower()
    
    # Swedish has unique characters not in English
    if any(ch in text_lower for ch in "åäö") or any(ch in text for ch in "ÅÄÖ"):
        return "sv"
    
    # Swedish-specific patterns: digraphs + common Swedish words for this domain
    swedish_patterns = [
        # Digraphs/trigraphs
        'sj', 'tj', 'ck', 'än', 'år', 'för', 'från', 'och', 'inom',
        # Common Swedish words (especially for grant/funding queries)
        'finns', 'utlysning', 'utlysningar', 'bidrag', 'ansökan',
        'vilka', 'mer', 'fler', 'flera', 'deadline', 'när', 'hur',
        'vem', 'kan', 'söka', 'det', 'den'
    ]
    
    # English-specific patterns
    english_patterns = [
        'th', 'wh', 'qu', 'what', 'the', 'are', 'for', 'from',
        'which', 'when', 'where', 'how', 'who', 'can', 'apply'
    ]
    
    swedish_score = sum(1 for pattern in swedish_patterns if pattern in text_lower)
    english_score = sum(1 for pattern in english_patterns if pattern in text_lower)
    
    # If Swedish patterns dominate, classify as Swedish
    if swedish_score > english_score:
        return "sv"
    elif english_score > swedish_score:
        return "en"
    else:
        # Tie or no patterns: default to Swedish (primary user base)
        return "sv"


def extract_topic_words(query: str) -> List[str]:
    """
    Extract meaningful topic words from query using linguistic heuristics.
    
    Strategy:
    1. Extract all words
    2. Score by "informativeness" (length, position, capitalization)
    3. Return only high-information words (likely nouns/content words)
    
    This adapts to any language/domain.
    """
    import re
    
    query_lower = query.lower()
    words = re.findall(r'\b\w+\b', query_lower)
    
    if not words:
        return []
    
    # Score each word by informativeness
    word_scores = {}
    for i, word in enumerate(words):
        score = 0
        
        # Length: longer words are typically more informative (nouns vs articles)
        if len(word) >= 3:
            score += len(word) * 0.5
        elif len(word) == 2:
            score += 2  # Keep 2-letter words like "ai"
        else:
            score -= 5  # Penalize single letters
        
        # Position: later words in queries are often more specific
        # "what are the ai grants?" → "ai" and "grants" are more important
        position_bonus = i / len(words) * 2
        score += position_bonus
        
        # Common function words (universal across languages) - penalize heavily
        if word in {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                    'could', 'should', 'can', 'may', 'might', 'must',
                    'what', 'which', 'who', 'when', 'where', 'why', 'how',
                    'this', 'that', 'these', 'those', 'there', 'any', 'some',
                    'vad', 'vilka', 'hur', 'när', 'var', 'finns', 'det', 'är',
                    'i', 'på', 'om', 'för', 'från', 'till', 'och', 'eller', 'inom'}:
            score -= 10
        
        # Domain-specific non-informative words
        if word in {'grants', 'grant', 'bidrag', 'calls', 'call', 'utlysningar',
                    'funding', 'finansiering', 'available', 'more', 'mer', 'fler'}:
            score -= 8
        
        # Agency names shouldn't be topics (they're filters)
        if word in {'vinnova', 'formas', 'forte', 'energimyndigheten', 'horizon',
                    'vetenskapsrådet', 'vr', 'tillvaxtverket', 'tillväxtverket'}:
            score -= 10
        
        word_scores[word] = score
    
    # Return words with positive scores (informative words)
    topic_words = [word for word, score in word_scores.items() if score > 0]
    
    # Debug: print scores for troubleshooting
    if topic_words:
        print(f"  💡 Topic word scores: {[(w, round(word_scores[w], 2)) for w in topic_words]}")
    
    # Deduplicate while preserving order
    seen = set()
    result = []
    for word in topic_words:
        if word not in seen:
            seen.add(word)
            result.append(word)
    
    return result

def detect_followup_with_gpt4o(
    current_query: str,
    history: List[Dict[str, Any]]
) -> tuple[bool, str, bool, str]:
    """
    Use GPT-4o to intelligently detect if this is a follow-up question and its type.
    
    Returns:
        (is_followup: bool, followup_type: str, wants_more: bool, reasoning: str)
        
    followup_type can be:
        - "single_item_reference": Asking about ONE specific thing (pronouns, implicit reference)
        - "general_question": General question about previous topics
        - "new_query": Not a follow-up
    
    wants_more:
        - True if user is asking for ADDITIONAL/MORE items beyond what was already shown
        - False for detail questions about previously shown items
    """
    
    # Don't call GPT if no history
    if not history or len(history) == 0:
        return False, "new_query", False, "No conversation history"
    
    # Build recent context (last 2-3 exchanges)
    recent_context = []
    for msg in history[-6:]:  # Last 3 user + 3 assistant messages
        role = msg.get('role', '')
        content = msg.get('content', '')[:300]  # Truncate long messages
        if role and content:
            recent_context.append(f"{role.upper()}: {content}")
    
    context_text = "\n".join(recent_context)
    
    prompt = f"""You are analyzing a conversation to detect if the current query is a follow-up question.

STEP 1: TOPIC SHIFT DETECTION (CHECK THIS FIRST!)
================================================
Does the current query ask about a COMPLETELY DIFFERENT SUBJECT AREA than the previous conversation?

Examples of TOPIC SHIFTS (→ new_query):
- Previous: AI/digitalization → Current: "sustainability grants?" ✅ NEW TOPIC
- Previous: AI/tech → Current: "healthcare grants?" ✅ NEW TOPIC  
- Previous: Energy → Current: "AI grants?" ✅ NEW TOPIC
- Previous: Sustainability → Current: "quantum computing?" ✅ NEW TOPIC
- Previous: AI → Current: "hållbarhet grants?" ✅ NEW TOPIC

Examples of SAME TOPIC (→ NOT topic shift):
- Previous: AI grants → Current: "who can apply?" ✅ SAME TOPIC (eligibility)
- Previous: Energy grants → Current: "deadline?" ✅ SAME TOPIC (detail)
- Previous: Sustainability → Current: "budget?" ✅ SAME TOPIC (detail)
- Previous: AI → Current: "fler AI utlysningar?" ✅ SAME TOPIC (same area)

STEP 2: QUESTION TYPE (only if NOT a topic shift)
================================================

RECENT CONVERSATION:
{context_text}

CURRENT USER QUERY:
{current_query}

CRITICAL: If asking about a NEW SUBJECT → type="new_query" (topic shift!)

FOLLOW-UP TYPES (for same topic):
- "single_item_reference": Uses pronouns OR asks about ONE specific item
  Examples: "När stänger den?", "What's the deadline?", "How do I apply to it?"
  
- "general_question": General question about previous topic
  Examples: "Vem kan söka?", "Budget?", "Rapportering?"
  
- "new_query": NEW topic, not referring to previous conversation
  Examples: "Vilka bidrag finns för AI?" (after discussing sustainability)

STEP 3: WANTS MORE? (Critical for list queries!)
================================================
Is the user asking for ADDITIONAL/MORE items beyond what was already shown?

Examples of "wants more":
- "finns det några mer ai utlysningar?"
- "are there any other grants?"
- "what else is available?"
- "show me more options"
- "andra möjligheter?"

NOT "wants more":
- "vem kan söka?" (detail question)
- "deadline?" (detail question)
- "how to apply?" (detail question)

Respond in JSON:
{{
  "is_followup": true/false,
  "followup_type": "single_item_reference" | "general_question" | "new_query",
  "wants_more": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation - focus on TOPIC SHIFT first"
}}"""

    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"},
            max_tokens=200
        )
        
        result = json.loads(completion.choices[0].message.content)
        is_followup = result.get("is_followup", False)
        followup_type = result.get("followup_type", "new_query")
        wants_more = result.get("wants_more", False)
        reasoning = result.get("reasoning", "No reasoning")
        confidence = result.get("confidence", 0.0)
        
        print(f"🤖 GPT-4o: followup={is_followup}, type={followup_type}, wants_more={wants_more}, confidence={confidence:.2f}")
        print(f"   {reasoning}")
        
        return is_followup, followup_type, wants_more, reasoning
    
    except Exception as e:
        print(f"⚠️ GPT-4o failed: {e}, fallback")
        # Simple fallback
        q_lower = current_query.lower().strip()
        is_short = len(current_query.split()) <= 5
        has_indicator = any(ind in q_lower for ind in ['deadline', 'när', 'budget', 'hur', 'vem'])
        uses_pronoun = any(word in q_lower.split() for word in ['den', 'det', 'it'])
        
        fallback_type = "single_item_reference" if uses_pronoun else "general_question"
        return (is_short and has_indicator), fallback_type, False, "Fallback"


def expand_query_with_synonyms(query: str) -> List[str]:
    """Expanderar frågan med svenska synonymer för bättre retrieval."""
    q_lower = query.lower()
    expansions = [query]  # Original först
    
    synonym_map = {
        "digitalisering": ["digital transformation", "it-system", "automation", "digitala lösningar"],
        "digital": ["digitalisering", "it", "teknologi", "smarta system"],
        "hållbar": ["hållbarhet", "grön omställning", "klimat", "miljö", "cirkulär ekonomi"],
        "industri": ["tillverkning", "produktion", "manufacturing"],
        "ai": ["artificial intelligence", "artificiell intelligens", "machine learning", "maskininlärning", "edge ai", "edge-ai"],
        "deadline": ["sista ansökningsdag", "stänger", "ansökningsperiod"],
        "krav": ["villkor", "behörighet", "förutsättningar"],
        "ansökan": ["ansöka", "ansökningsprocess", "hur man söker"],
        "medfinansiering": ["egenfinansiering", "projektfinansiering", "stödnivå"],
        "rapportering": ["slutrapport", "redovisning", "uppföljning"],
    }
    
    for key, synonyms in synonym_map.items():
        if key in q_lower:
            # Use more synonyms for AI (4) to catch Edge-AI, Artificial Intelligence variants
            max_synonyms = 4 if key == "ai" else 2
            expansions.extend(synonyms[:max_synonyms])
    
    # Deduplicate
    seen = set()
    unique = []
    for exp in expansions:
        if exp.lower() not in seen:
            seen.add(exp.lower())
            unique.append(exp)
    
    return unique[:6]  # Max 6 varianter


# TOPIC-SPECIFIKA SYNONYMER FÖR TITLE/TAG-FILTRET
TOPIC_SYNONYM_MAP = {
    "ai": [
        "ai",
        "artificial intelligence",
        "artificiell intelligens",
        "machine learning",
        "maskininlärning",
        "edge ai",
        "edge-ai",
        "intelligent",
    ],
    "hållbarhet": [
        "hållbarhet",
        "hållbar",
        "sustainability",
        "sustainable",
        "grön omställning",
        "green transition",
        "cirkulär ekonomi",
        "circular economy",
        "klimat",
        "miljö",
    ],
    "digitalisering": [
        "digitalisering",
        "digitalization",
        "digital transformation",
        "digitala lösningar",
        "digitala system",
    ],
}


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
            topic_variants = TOPIC_SYNONYM_MAP.get(topic.lower(), [topic])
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
                    should_include = (embedding_rank <= 10)
                    if should_include:
                        best_source += " (weak_but_top_ranked)"
        
        elif mode == "loose":
            # Alla matcher (både starka och svaga)
            should_include = (max_score >= 1)
        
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


# FORTSÄTTNING AV ORIGINAL-FUNKTIONER
def fuse_query_embeddings(emb_list: List[List[float]], weights: Optional[List[float]] = None) -> np.ndarray:
    """Fusionerar flera embeddings till en viktat medelvärde."""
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


def translate_query_cross_language(q: str) -> str:
    """
    Translates query to the OTHER language (Swedish↔English).
    No language detection needed - GPT figures it out.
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
    
    # 3. Embed both sets
    embs_orig = embed(None, variants_original)
    embs_trans = embed(None, variants_translated)
    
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



# POSTGRES SEARCH
def _to_pgvector_literal(vec: List[float]) -> str:
    """Konverterar lista till pgvector-format."""
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def map_domain_to_source(domain_hint: Optional[str]) -> Optional[str]:
    """Mappar domain hint till source-värde i DB."""
    if not domain_hint:
        return None
    
    # Exakt mapping (bättre än substring-matching)
    mapping = {
        "vinnova.se": "vinnova",
        "forte.se": "forte",
        "formas.se": "formas",
        "vr.se": "vr",
        "energimyndigheten.se": "energimyndigheten",
        "ec.europa.eu": "horizon",
        "strategiska.se": "ssf",
        "energiforsk.se": "energiforsk",
        "infrasweden.nu": "infrasweden",
        "msb.se": "msb",
        "tillvaxtverket.se": "tillvaxtverket",
    }

    # Alias som ofta används som domain_hint eller agency-strängar
    alias_mapping = {
        "vinnova": "vinnova",
        "forte": "forte",
        "formas": "formas",
        "vr": "vr",
        "vetenskapsrådet": "vr",
        "energimyndigheten": "energimyndigheten",
        "horizon": "horizon",
        "horizon europe": "horizon",
        "ssf": "ssf",
        "energiforsk": "energiforsk",
        "infrasweden": "infrasweden",
        "msb": "msb",
        "tillvaxtverket": "tillvaxtverket",
        "tillväxtverket": "tillvaxtverket",
    }
    
    d = domain_hint.lower()
    if d in mapping:
        return mapping[d]
    if d in alias_mapping:
        return alias_mapping[d]
    return None


def guess_tags_from_query(q: str) -> List[str]:
    """
    Gissar tags från frågan.

    Viktigt: vi undviker att hårdkoda ämnesområden (AI, hälsa, etc.)
    och förlitar oss i stället på semantiska embeddings + GPT-filtrering.
    """
    return []


def search_calls_pg_improved(
    query: str,
    top_k: int = 20,
    domain_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """vektorsökning med:
    1. Cross-language search (Swedish + English vectors)
    2. Domain filtering
    3. Hybrid re-ranking with MULTIPLICATIVE bonuses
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
    from datetime import datetime, date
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
        import re as _re
        call_name_patterns = [
            r'for (?:the )?([A-Z][A-Za-z\s]+?)(?:\s+grant|\s+in|\s+for)',
            r'about (?:the )?([A-Z][A-Za-z\s]+?)(?:\s+grant|\s+in|\s+for)',
            r'(?:grant|call|funding)\s+(?:for|about)\s+([A-Z][A-Za-z\s]+)',
            r'\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)+)\b',
        ]
        
        for pattern in call_name_patterns:
            match = _re.search(pattern, query)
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
        
        #MULTIPLICATIVE SCORING: Bonuses amplify good matches, don't rescue bad ones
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
    """Hämtar fullständiga call-rader från DB baserat på URL (för follow-ups)."""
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
        from datetime import datetime, date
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

def extract_metadata_from_sections(section_chunks) -> Dict[str, str]:
    """
    Extraherar specifik metadata (ansökningsprocess, behörighet, budget) från section_chunks.
    """
    metadata = {
        'application_process': '',
        'eligibility': '',
        'budget': '',
        'focus_areas': ''
    }
    
    if not section_chunks or not isinstance(section_chunks, list):
        return metadata
    
    keywords = {
        'application_process': [
            'ansökan', 'ansökningsprocess', 'hur du ansöker', 'så söker du',
            'viktigt att veta innan du ansöker', 'apply', 'application process',
            'how to apply', 'before you apply'
        ],
        'eligibility': [
            'behörighet', 'vem kan söka', 'who can apply', 'eligible',
            'eligibility', 'requirements', 'krav', 'förutsättningar'
        ],
        'budget': [
            'budget', 'finansiering', 'funding', 'stödnivå', 'bidrag',
            'support level', 'grant amount', 'medel'
        ],
        'focus_areas': [
            'fokusområden', 'områden', 'focus areas', 'topics', 'ämnen',
            'inriktning', 'scope', 'call content'
        ]
    }
    
    for chunk in section_chunks:
        if not isinstance(chunk, dict):
            continue
        
        heading = (chunk.get('heading') or '').lower()
        content = chunk.get('content', '')
        
        for meta_type, keyword_list in keywords.items():
            if any(kw in heading for kw in keyword_list):
                if metadata[meta_type]:
                    metadata[meta_type] += f"\n\n{content}"
                else:
                    metadata[meta_type] = content
                break
    
    return metadata

def build_rich_context_v2(
    rows: List[Dict[str, Any]],
    query: str,
    max_length: int = 80000
) -> tuple[str, List[str]]:
    """
    Bygger rik kontext - trunkerar varje källa vid behov
    
    Always use same max_sources for consistency
    """
    if not rows:
        return "", []
    
    ql = query.lower()
    wants_multiple = any(word in ql for word in [
        'vilka', 'what grants', 'what funding', 'list', 'lista',
        'alla', 'all', 'available', 'finns det', 'are there',
        'anymore', 'more', 'fler'
    ])
    
    # Consistent limit, always use generous limits for list queries
    if wants_multiple:
        max_sources = min(5, len(rows))
        print(f"📊 Multi-result query detected → showing top {max_sources} sources")
    else:
        # Even for "specific" queries, use 5 if there are that many good results
        max_sources = min(5, len(rows))
        print(f"📊 Specific query → showing top {max_sources} sources")
    
    context_blocks = []
    ordered_sources: List[str] = []
    seen_urls = set()
    total_len = 0
    max_per_source = 8000
    
    for idx, row in enumerate(rows[:max_sources]):
        if total_len > max_length:
            print(f"⚠️ Max längd nådd efter {len(context_blocks)} källor")
            break
        
        source = row.get('source', 'okänd')
        title = row.get('title', 'Okänd titel')
        description = row.get('description', '')
        url = row.get('url', '')
        deadline = row.get('deadline', 'Ej angiven')
        tags = row.get('taxonomy_tags', [])
        score = row.get('final_score', row.get('score', 0))
        
        if len(description) > max_per_source:
            description = description[:max_per_source] + "\n\n...(beskrivning trunkerad)"
        
        block_parts = [
            f"\n{'='*70}",
            f"KÄLLA {idx + 1}: {source.upper()} (Relevans: {score:.2f})",
            f"{'='*70}",
            f"\n📌 **{title}**",
            f"🔗 **URL:** {url}",
            f"📅 **Deadline:** {deadline}",
        ]
        
        if tags:
            if isinstance(tags, str):
                block_parts.append(f"🏷️ **Områden:** {tags}")
            else:
                block_parts.append(f"🏷️ **Områden:** {', '.join(tags)}")
        
        if description and len(description) > 50:
            block_parts.append(f"\n📄 **Beskrivning:**\n{description}")
        
        section_chunks = row.get('section_chunks')
        if section_chunks:
            if isinstance(section_chunks, str):
                try:
                    section_chunks = json.loads(section_chunks)
                except Exception:
                    section_chunks = None
            
            if isinstance(section_chunks, list) and section_chunks:
                metadata = extract_metadata_from_sections(section_chunks)
                
                if metadata['application_process']:
                    app_process = metadata['application_process']
                    if len(app_process) > 2000:
                        app_process = app_process[:2000] + "\n...(trunkerad)"
                    block_parts.append(f"\n📋 **Ansökningsprocess:**\n{app_process}")
                
                if metadata['eligibility']:
                    eligibility = metadata['eligibility']
                    if len(eligibility) > 1500:
                        eligibility = eligibility[:1500] + "\n...(trunkerad)"
                    block_parts.append(f"\n👥 **Behörighet:**\n{eligibility}")
                
                if metadata['budget']:
                    budget = metadata['budget']
                    if len(budget) > 1000:
                        budget = budget[:1000] + "\n...(trunkerad)"
                    block_parts.append(f"\n💰 **Budget/Finansiering:**\n{budget}")
                
                if metadata['focus_areas']:
                    focus = metadata['focus_areas']
                    if len(focus) > 1500:
                        focus = focus[:1500] + "\n...(trunkerad)"
                    block_parts.append(f"\n🎯 **Fokusområden:**\n{focus}")
        
        block_text = "\n".join(block_parts)
        
        context_blocks.append(block_text)
        total_len += len(block_text)
        
        if url and url not in seen_urls:
            seen_urls.add(url)
            ordered_sources.append(url)
    
    context = "\n\n".join(context_blocks)
    
    print(f"✅ Byggde kontext från {len(context_blocks)} källor ({total_len} tecken)")
    
    return context, ordered_sources

def is_complex_query(query: str) -> bool:
    """Detekterar komplexa frågor."""
    indicators = [
        r'\?.*\?',
        r'\b(och|samt)\b.*\?',
        r'\b(hur|process|steg|guide)\b',
        r'\b(skillnad|jämför|kontra)\b',
        lambda q: len(q) > 100,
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
    """Justerar antal resultat baserat på frågetyp."""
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


async def stream_llm(
    prompt: str,
    lang: str = "sv",
    session_id: str = None,
    history=None,
    domain_hint: str | None = None,
    original_query: str | None = None,
    sources: List[str] | None = None
):
    """Streamar tokens från LLM."""
    full_response = ""
    
    if sources:
        sources_data = [
            {
                "source": url.split('/')[2].replace('www.', '') if '://' in url else 'unknown',
                "url": url
            }
            for url in sources
        ]
        yield f"data: {json.dumps({'sources': sources_data})}\n\n"
    
    for token in gpt4o_generate_stream(
        prompt=prompt,
        lang=lang,
        domain_hint=domain_hint,
        original_query=original_query
    ):
        full_response += token
        yield f"data: {json.dumps({'token': token})}\n\n"
    
    if session_id and history is not None:
        history.append({"role": "assistant", "content": full_response})
        save_chat_history(session_id, history)
    
    yield f"data: {json.dumps({'done': True})}\n\n"


# Intent hints
INTENT_HINTS = {
    "application_process": "Fokusera på konkreta steg i ansökningsprocessen.",
    "consortium_requirements": "Fokusera på konsortiekrav, roller, medfinansiering.",
    "find_calls_for_idea": "Lista relevanta utlysningar med titlar och deadlines.",
    "eligibility": "Fokusera på 'Vem kan söka' och behörighetskrav.",
    "reporting": "Fokusera på rapporteringsprocess och dokument.",
    "general": "Ge ett informativt svar med källor.",
}


def detect_agency_from_domain(domain_hint: str | None) -> str:
    """Detekterar agency från domain hint."""
    if not domain_hint:
        return "Vinnova"
    d = domain_hint.lower()
    if "vinnova" in d:
        return "Vinnova"
    if "formas" in d:
        return "Formas"
    if "energimyndigheten" in d:
        return "Energimyndigheten"
    if "horizon" in d or "ec.europa" in d:
        return "Horizon Europe"
    if "vr.se" in d:
        return "Vetenskapsrådet"
    if "forte" in d:
        return "Forte"
    if "tillvaxtverket" in d:
        return "Tillväxtverket"
    return "Vinnova"


def is_category_query(query: str) -> bool:
    """
    Detekterar breda kategorifrågor som:
    'vilka utlysningar...', 'what grants...', 'any funding calls...'
    
    Viktigt: vi använder bara FRÅGEFORM + ord som 'utlysningar/bidrag/grants',
    inte hårdkodade ämnesord (AI, hälsa, energi etc).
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


@router.post("/stream")
async def chat_stream(req: Request):
    """chat-endpoint med bättre retrieval och context."""
    body = await req.json()
    session_id = body.get("session_id") or str(uuid.uuid4())
    history = get_chat_history(session_id) or []
    print(f"🧠 Loaded chat history for session {session_id}: {len(history)} messages")
    q = body.get("message", "").strip()
    
    if not q:
        return StreamingResponse(
            stream_llm(
                prompt="⚠️ Tom fråga.",
                session_id=session_id,
                history=history
            ),
            media_type="text/event-stream"
        )
    
    # CONVERSATIONAL AWARENESS: Detect follow-up questions using GPT-4o
    is_followup = False
    followup_type = "new_query"
    wants_more = False
    previous_grants: List[Dict[str, Any]] = []
    
    if history and len(history) > 0:
        # Use GPT-4o for intelligent follow-up detection WITH type classification
        is_followup, followup_type, wants_more, reasoning = detect_followup_with_gpt4o(q, history)
        
        if is_followup:
            print(f"✅ FOLLOW-UP DETECTED: type={followup_type}, wants_more={wants_more}")
            print(f"   Reasoning: {reasoning}")
            
            if wants_more:
                print(f"🔄 User wants MORE grants - will do fresh search and exclude previous")
            
            # Extract previous grants from history metadata
            for msg in reversed(history[-20:]):  # Check last 20 messages
                if msg.get('role') == 'user' and 'metadata' in msg:
                    prev_grants = msg['metadata'].get('discussed_grants', [])
                    if prev_grants:
                        # Add to previous_grants list (avoiding duplicates by URL)
                        existing_urls = {g.get('url') for g in previous_grants}
                        for g in prev_grants:
                            if g.get('url') and g.get('url') not in existing_urls:
                                previous_grants.append(g)
                                existing_urls.add(g.get('url'))
            
            # Filter previous_grants to only include grants relevant to current query topic
            if previous_grants and not wants_more:  
                topic_words_followup = extract_topic_words(q)

                # Rensa bort noise words som bara signalerar "fler" / "andra", inte själva ämnet
                noise_words_followup = {
                    "flera", "fler", "mer", "more", "andra", "other"
                }
                topic_words_followup = [
                    w for w in topic_words_followup
                    if w not in noise_words_followup
                ]

                if topic_words_followup:
                    filtered_previous: List[Dict[str, Any]] = []

                    for grant in previous_grants:
                        title = (grant.get('title') or '').lower()

                        has_topic = any(
                            re.search(r'\b' + re.escape(topic.lower()) + r'\b', title)
                            for topic in topic_words_followup
                        )

                        if has_topic:
                            filtered_previous.append(grant)

                    if filtered_previous:
                        print(
                            f"🔍 Filtered previous grants by topic "
                            f"({', '.join(topic_words_followup[:3])}): "
                            f"{len(previous_grants)} → {len(filtered_previous)}"
                        )
                        previous_grants = filtered_previous

            elif previous_grants and wants_more:
                # Här låter vi previous_grants vara orört, senare i pipelinen
                # används ALLA dessa för att filtrera bort dubbletter (titel/URL)
                print(
                    f"🔒 Skipping topic filtering for wants_more - excluding ALL "
                    f"{len(previous_grants)} previous grants via title/url matching"
                )
            
            if previous_grants:
                print(f"✅ FOUND {len(previous_grants)} previous grants from entire conversation history")
                for idx, g in enumerate(previous_grants[:10], 1):  # Show first 10
                    print(f"   Grant {idx}: {g.get('title', '')[:60]}")
            else:
                print(f"⚠️ Follow-up detected but NO previous grants in metadata")
            
            #TOPIC CHANGE DETECTION: Use embedding similarity (only if not wants_more)
            if previous_grants and not wants_more:
                try:
                    # Combine previous grant titles
                    prev_titles = " ".join([g.get('title', '')[:100] for g in previous_grants[:3]])
                    
                    # Get embeddings
                    prev_embed = np.array(embed(None, [prev_titles])[0])
                    query_embed = np.array(embed(None, [q])[0])
                    
                    # Normalize
                    prev_norm = prev_embed / (np.linalg.norm(prev_embed) + 1e-10)
                    query_norm = query_embed / (np.linalg.norm(query_embed) + 1e-10)
                    
                    # Calculate cosine similarity
                    similarity = float(np.dot(prev_norm, query_norm))

                    # Smart threshold based on followup_type
                    if followup_type == "general_question":
                        threshold = 0.20
                    elif followup_type == "new_query":
                        threshold = 0.30
                    else:
                        threshold = 0.25

                    if similarity < threshold:
                        print(f"🆕 NEW TOPIC detected (similarity: {similarity:.3f}, threshold: {threshold}) - doing fresh search")
                        is_followup = False
                        previous_grants = []
                    else:
                        print(f"♻️ SAME TOPIC (similarity: {similarity:.3f}, threshold: {threshold}) - using previous grants as context")
                
                except Exception as e:
                    print(f"⚠️ Topic detection failed: {e}, treating as follow-up")
                
            # SEMANTIC OVERRIDE: single-item-reference detection
            # But NOT if user already wants_more=True (respect GPT-4o's classification)
            if is_followup and previous_grants and not wants_more:
                try:
                    q_emb = np.array(embed(None, [q])[0])
                    q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)

                    sims = []
                    for g in previous_grants:
                        title = g.get('title') or ''
                        t_emb = np.array(embed(None, [title])[0])
                        t_emb = t_emb / (np.linalg.norm(t_emb) + 1e-10)
                        sims.append(float(np.dot(q_emb, t_emb)))

                    max_sim = max(sims)
                    # ONE clear winner → force single_item_reference
                    if sims.count(max_sim) == 1 and max_sim > 0.35:
                        followup_type = "single_item_reference"
                        print(f"🔒 Semantic override → single_item_reference (sim={max_sim:.3f})")

                except Exception as e:
                    print(f"⚠️ Semantic single-item override failed: {e}")
        else:
            print(f"❌ NOT a follow-up: '{q}'")
    
    print(f"🔄 Conversational: followup={is_followup}, type={followup_type}, wants_more={wants_more}, grants={len(previous_grants)}")
    
    # RELEVANCE CHECK - SKIP for follow-up questions!
    if not is_followup and not is_relevant_query(q):
        print(f"🚫 Irrelevant query blocked: {q[:50]}...")
        
        # Simple heuristic for rejection message based on Swedish characters
        if any(ch in q for ch in "åäöÅÄÖ"):
            rejection = "Jag ber om ursäkt men jag kan bara hjälpa med frågor om forskningsfinansiering."
        else:
            rejection = "Sorry i can only help with questions about research funding."
        
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": rejection})
        save_chat_history(session_id, history)
        
        async def rejection_stream():
            yield f"data: {json.dumps({'token': rejection})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        
        return StreamingResponse(
            rejection_stream(),
            media_type="text/event-stream"
        )
    
    # Query är RELEVANT, fortsätt med normal/conversational RAG
    
    # Intent + domain
    try:
        intent = detect_intent_semantic(q, None)
    except TypeError:
        intent = detect_intent_semantic(q)
    
    domain_hint = detect_domain_hint(q)
    
    # Category override (max 5 grants)
    if is_category_query(q):
        print("🎯 Category query detected → returning up to 5 grants")
        intent = "category_list"
    
    # Heuristisk override: generella "bidrag/grants/funding/utlysningar"-frågor → lista utlysningar
    q_lower_global = q.lower()
    if intent in ("general", "eligibility", "application_process"):
        if any(kw in q_lower_global for kw in ["bidrag", "grant", "grants", "finansiering", "funding", "utlysning", "utlysningar", "calls", "call"]):
            if not any(kw in q_lower_global for kw in [
                "hur ansöker", "how do i apply", "how to apply",
                "vem kan söka", "who can apply", "eligibility", "behörighet"
            ]):
                print("🎯 Intent override → 'find_calls_for_idea' (funding-style question)")
                intent = "find_calls_for_idea"
    
    # Tags (just now a placeholder – no hardcoded topics)
    tags = guess_tags_from_query(q)
    
    rows: List[Dict[str, Any]] = []
    used_followup_context = False
    k = 20  # default, will be adjusted if we do normal RAG search

    # SPECIALHANDLING FÖR FOLLOW-UPS: använd tidigare grants som RAG-kontext
    if is_followup and previous_grants and not wants_more:
        prev_urls = [g.get("url") for g in previous_grants if g.get("url")]
        if prev_urls:
            rows = fetch_calls_by_urls(prev_urls)
            if rows:
                used_followup_context = True
                print(f"🧵 Använder {len(rows)} tidigare utlysningar som kontext för follow-up-fråga")
    
    # Om vi INTE lyckades få rader från tidigare grants → fall tillbaka till normal RAG
    if not rows:
        # MULTI-AGENCY SEARCH for diversity (handles Horizon dominance)
        if intent == "category_list" and not domain_hint:
            print("🌍 Multi-agency search for diversity (no specific agency mentioned)...")
            
            # Define agencies to search
            agencies = ['horizon', 'vinnova', 'energimyndigheten', 'forte', 'formas', 'vr', 'tillvaxtverket']
            all_results: List[Dict[str, Any]] = []
            seen_grants = set()  # Track duplicates using (title, url) combo
            
            # Search each agency separately
            for agency in agencies:
                agency_rows = search_calls_pg_improved(
                    q,
                    top_k=10,  # Get top 10 from each
                    domain_hint=agency,
                )
                
                if agency_rows:
                    # Deduplicate using (title, url) combo
                    unique_agency_rows: List[Dict[str, Any]] = []
                    for row in agency_rows:
                        url = row.get('url', '')
                        title = row.get('title', '')
                        
                        unique_key = (title[:100].strip(), url)
                        
                        if unique_key not in seen_grants:
                            seen_grants.add(unique_key)
                            if not row.get('source'):
                                row['source'] = agency
                            unique_agency_rows.append(row)
                    
                    all_results.extend(unique_agency_rows)
                    print(f"  📊 {agency}: {len(unique_agency_rows)} unique results (filtered {len(agency_rows) - len(unique_agency_rows)} duplicates)")
            
            rows = all_results
            print(f"✅ Combined multi-agency search: {len(rows)} total unique results")
        else:
            # Normal search for non-category queries or agency-specific
            k = adjust_k_for_query(q, base_k=20)
            rows = search_calls_pg_improved(
                q,
                top_k=k,
                domain_hint=domain_hint,
            )
        
        print(f"📡 Normal RAG-sökning användes (rows={len(rows)})")
    else:
        print(f"📚 Follow-up-kontext: {len(rows)} rows hämtade från tidigare grants")
    
    # DEDUPLICATE by (title, url) combo (for non-multi-agency searches)
    if intent != "category_list":  # Already deduped in multi-agency loop
        seen_grants = set()
        unique_rows: List[Dict[str, Any]] = []
        for row in rows:
            url = row.get('url', '')
            title = row.get('title', '')
            
            unique_key = (title[:100].strip(), url)
            if unique_key not in seen_grants:
                seen_grants.add(unique_key)
                unique_rows.append(row)
            elif not url and not title:  # Keep rows without URL or title
                unique_rows.append(row)
        
        if len(unique_rows) < len(rows):
            print(f"🧹 Deduplication: {len(rows)} → {len(unique_rows)} unique grants")
        
        rows = unique_rows
    
    # FILTER: Exclude previously shown grants if user wants MORE
    if is_followup and wants_more and previous_grants:
        prev_titles = {g.get("title", "")[:100].lower().strip() for g in previous_grants if g.get("title")}
        prev_urls = {g.get("url") for g in previous_grants if g.get("url")}
        original_count = len(rows)
        
        filtered_rows_more: List[Dict[str, Any]] = []
        for r in rows:
            row_title = (r.get('title') or '')[:100].lower().strip()
            row_url = r.get('url')
            
            # Exclude if either title or URL matches
            if row_title not in prev_titles and row_url not in prev_urls:
                filtered_rows_more.append(r)
        
        rows = filtered_rows_more
        
        if len(rows) < original_count:
            print(f"🧹 Filtered out {original_count - len(rows)} previously shown grants (user wants MORE)")
            print(f"   Excluded titles: {prev_titles}")
    
    # HYBRID SCORING ÄR TILLRÄCKLIGT
    print(f"✅ Using hybrid scoring only (no GPT semantic filter)")
    
    # Lista-läge (kategori / hitta utlysningar för idé)
    if intent in ("category_list", "find_calls_for_idea"):
        # Alltid sortera på final_score innan list-läge
        rows.sort(key=lambda x: x.get('final_score', x.get('score', 0)), reverse=True)

        # 1) Rensa topic words från brus ("flera", "utlysningar", etc.)
        raw_topic_words = extract_topic_words(q)
        noise_words = {
            "flera", "fler", "mer", "more", "andra", "other", "inom",
            "utlysningar", "utlysning", "bidrag", "grant", "grants",
            "funding", "finansiering", "calls", "call"
        }
        topic_words = [w for w in raw_topic_words if w not in noise_words]

        # Specifikt fall: om frågan innehåller "ai" → se till att "ai" finns med
        q_lower_topic = q.lower()
        if "ai" in q_lower_topic and "ai" not in topic_words:
            topic_words.append("ai")

        print(f"🔍 Extracted (clean) topic words from '{q}': {topic_words}")

        if topic_words:
            # Använd två-nivåers filter-systemet
            filter_mode = get_filter_mode_for_intent(intent, topic_words)
            original_count = len(rows)
            original_rows = rows[:]  # Spara kopia innan filtrering
            
            rows = apply_topic_filter(
                calls=rows,
                topic_words=topic_words,
                mode=filter_mode
            )
            
            # Logga resultat tydligt
            log_topic_filter_results(
                original_count=original_count,
                filtered_calls=rows,
                topic_words=topic_words,
                mode=filter_mode
            )
            
            #DYNAMIC FALLBACK: Om strict gav för få resultat → pröva balanced
            # 1) If strict found any STRONG matches (score == 2) → keep ONLY those.
            # 2) Only if there are NO strong matches, and strict found few rows,
            #    we try balanced mode for better coverage.
            if filter_mode == "strict" and len(rows) > 0:
                strict_rows = rows[:]
                strict_count = len(strict_rows)

                # Plocka ut bara starka matcher (score == 2)
                strict_strong = [
                    c for c in strict_rows
                    if c.get("_match_info", {}).get("score") == 2
                ]

                if strict_strong:
                    # ✅ Vi har riktiga, starka träffar → använd bara dem
                    print(f"✅ Strict mode found {len(strict_strong)} strong matches – skipping balanced fallback")
                    rows = strict_strong
                elif strict_count < 3 and not (is_followup and wants_more):
                    # ❌ Inga starka & få träffar totalt → prova balanced
                    print(f"⚠️ Strict mode only found {strict_count} weak results - trying balanced mode for better coverage...")

                    balanced_rows = apply_topic_filter(
                        calls=original_rows,
                        topic_words=topic_words,
                        mode="balanced"
                    )

                    if len(balanced_rows) > strict_count:
                        print(f"✅ Balanced mode found {len(balanced_rows)} results (better coverage)")
                        rows = balanced_rows
                        filter_mode = "balanced"
                    else:
                        print(f"⚠️ Balanced mode didn't help - sticking with {strict_count} strict results")
                        rows = strict_rows
                else:
                    # Antingen tillräckligt många strict-träffar,
                    # eller wants_more-queries där vi inte vill bredda.
                    if is_followup and wants_more:
                        print("🔒 Skipping balanced fallback for 'wants_more' query - keeping strict results only")
            
            # Om inga matcher alls → fallback till embeddings (med varning)
            # EXCEPT: För wants_more queries - hellre "inga fler" än brus
            if not rows:
                if is_followup and wants_more:
                    print(f"🛑 No focused {', '.join(topic_words)} matches for 'wants_more' – keeping rows empty to trigger no-more-message")
                    # rows lämnas tom → zero-result-hanteringen tar över senare
                else:
                    print(f"⚠️ Topic filter (mode={filter_mode}) found no matches – falling back to pure embedding ranking")
                    rows = original_rows  # 🔙 Återställ till original för fallback
        else:
            print("⚠️ No clean topic words → skipping topic filter, using embeddings only")
        
        # Sortera efter match_score (stark först), sedan final_score
        rows.sort(key=lambda x: (
            -x.get('_match_info', {}).get('score', 0),  # Stark match först
            -x.get('final_score', 0)  # Sen efter relevans
        ))

        # Hur många vi faktiskt skickar vidare till LLM (och därmed till användaren)
        max_grants = min(len(rows), 5)
        rows = rows[:max_grants]
        print(f"🎯 List-mode → returning {len(rows)} grants")

        print(f"\n📤 Grants sent to LLM:")
        for i, r in enumerate(rows, 1):
            title_str = (r.get('title') or 'Utan titel')[:60]
            src_str = r.get('source', '?')
            final_score = r.get('final_score', 0)
            match_info = r.get('_match_info', {})
            match_score = match_info.get('score', 0)
            match_source = match_info.get('source', 'N/A')
            
            print(f"  {i}. [final={final_score:.3f}, match={match_score}:{match_source}] [{src_str}] {title_str}")
    
    # EDGE-CASE ZERO-DETECTION FOR IRRELEVANT GRANTS (agency-specific)
    if domain_hint and rows:
        max_final_score = max([r.get('final_score', 0) for r in rows])
        
        if max_final_score < 0.55:
            print(f"🚨 EDGE CASE: Agency-specific query with low max score ({max_final_score:.2f}) → likely irrelevant")
            rows = []  # Clear results to trigger zero-result handling
    
    # ZERO-RESULT-HANTERING
    if not rows:
        print("🚫 Zero results after filtering – sending explicit no-calls message")

        # Plocka ut topic-ord för meddelandet   
        topic_words_zero = extract_topic_words(q)
        topic_text = "den här typen av utlysningar"
        if topic_words_zero:
            # Special handling for common topics - more natural phrasing
            if "ai" in [w.lower() for w in topic_words_zero]:
                topic_text = "AI"
            elif "hållbarhet" in [w.lower() for w in topic_words_zero] or "hållbar" in [w.lower() for w in topic_words_zero]:
                topic_text = "hållbarhet"
            elif "digitalisering" in [w.lower() for w in topic_words_zero]:
                topic_text = "digitalisering"
            else:
                topic_text = " ".join(topic_words_zero[:3])

        # Försök hitta agency från domain_hint eller frågan
        agency_name = None
        if domain_hint:
            agency_name = detect_agency_from_domain(domain_hint)

        if not agency_name:
            q_lower_zero = q.lower()
            if "vinnova" in q_lower_zero:
                agency_name = "Vinnova"
            elif "energimyndigheten" in q_lower_zero:
                agency_name = "Energimyndigheten"
            elif "formas" in q_lower_zero:
                agency_name = "Formas"
            elif "forte" in q_lower_zero:
                agency_name = "Forte"
            elif "vetenskrådet" in q_lower_zero or "vr" in q_lower_zero:
                agency_name = "Vetenskapsrådet"
            elif "horizon" in q_lower_zero:
                agency_name = "Horizon Europe"
            elif "tillväxtverket" in q_lower_zero or "tillvaxtverket" in q_lower_zero:
                agency_name = "Tillväxtverket"

        # Enkel språkdetektion
        is_swedish = detect_language(q) == "sv"

        # Skilj på "inga calls" vs "inga fler calls"
        if is_followup and wants_more and previous_grants:
            # Användare har redan sett calls inom samma topic och vill ha fler
            if is_swedish:
                if agency_name:
                    msg = f"Det finns tyvärr inga fler utlysningar om {topic_text} hos {agency_name} utöver dem ni redan har tittat på."
                else:
                    msg = f"Det finns tyvärr inga fler utlysningar om {topic_text} utöver dem vi redan har gått igenom."
            else:
                if agency_name:
                    msg = f"There are no more {topic_text} calls at {agency_name} beyond the ones you've already seen."
                else:
                    msg = f"There are no more {topic_text} calls available beyond the ones we've already looked at."
        else:
            # Första frågan / ny topic: inga calls alls
            if is_swedish:
                if agency_name:
                    msg = f"Tyvärr finns det inga utlysningar om {topic_text} hos {agency_name} just nu."
                else:
                    msg = f"Tyvärr finns det inga utlysningar om {topic_text} hos de aktuella finansiärerna just nu."
            else:
                if agency_name:
                    msg = f"Unfortunately there are no {topic_text} calls at {agency_name} right now."
                else:
                    msg = f"Unfortunately there are no {topic_text} calls available from the connected funders right now."

        # Spara i historik
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": msg})
        save_chat_history(session_id, history)

        async def zero_result_stream():
            yield f"data: {json.dumps({'token': msg})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"

        return StreamingResponse(
            zero_result_stream(),
            media_type="text/event-stream"
        )
    
    context, ordered_sources = build_rich_context_v2(rows, q)
    
    if not context:
        print("⚠️ Tom kontext - använder fallback")
    else:
        print(f"📚 Kontext: {len(context)} tecken, {len(ordered_sources)} källor")
    
    # Intent hint (baseline)
    hint = INTENT_HINTS.get(intent, INTENT_HINTS["general"])

    # Intent hint override för kategori-frågor
    if intent == "category_list":
        intent_hint = "category_list"
    elif intent == "find_calls_for_idea":
        intent_hint = "category_list"
    else:
        intent_hint = hint
    
    # Agency
    agency = detect_agency_from_domain(domain_hint)
    
    # Add conversational context for follow-up questions
    conversational_context = ""
    if is_followup and previous_grants and not wants_more:
        conversational_context = f"""
🔄 CONVERSATIONAL CONTEXT - PREVIOUSLY DISCUSSED GRANTS:
{'='*70}
The user recently asked about the following grants:
"""
        for i, grant in enumerate(previous_grants, 1):
            conversational_context += f"\n{i}. {grant.get('title', 'Unknown')} ({grant.get('source', 'unknown source')})"
            conversational_context += f"\n   Deadline: {grant.get('deadline', 'not specified')}"
            conversational_context += f"\n   URL: {grant.get('url', '')}"
        
        conversational_context += f"""

🚨 IMPORTANT: If the current question ("{q}") refers to these grants:
- Answer in relation to these specific grants
- Focus primarily on these grants and don't introduce new grants unless absolutely necessary
- Mention the grant name when answering
- If the question is "what is the deadline?" → answer with the deadline for the most recently discussed grant
- If the question is "how do I apply?" → provide the application process for the most recently discussed grant
{'='*70}
"""
    elif is_followup and previous_grants and wants_more:
        # Exclusion note for "wants more" queries
        prev_grant_names = [g.get('title', '')[:80] for g in previous_grants]
        
        conversational_context = f"""
🚨🚨🚨 CRITICAL - USER WANTS NEW GRANTS (NOT REPEATS) 🚨🚨🚨
{'='*70}

PREVIOUSLY DISCUSSED GRANTS (DO NOT SHOW AGAIN):
"""
        for idx, name in enumerate(prev_grant_names, 1):
            conversational_context += f"\n❌ {idx}. {name}"
        
        conversational_context += f"""

🔴 MANDATORY RULES FOR THIS RESPONSE:
1. The conversation history above contains grants the user ALREADY SAW
2. You MUST show DIFFERENT grants (provided in CONTEXT below)
3. Before mentioning ANY grant, verify it's NOT in the ❌ list above
4. The NEW grants are in the CONTEXT section below this instruction
5. Use ONLY the NEW grants from context, NOT the old ones from history

CURRENT TASK: Show the NEW grants that are in the context below.
These are DIFFERENT from what the user already saw.
{'='*70}
"""
        print(f"🚨 DEBUG: Built conversational_context for wants_more")
        print(f"🚨 DEBUG: Length = {len(conversational_context)} chars")
        print(f"🚨 DEBUG: First 200 chars: {conversational_context[:200]}")
    
    system_prompt = build_system_prompt(
        agency=agency,
        user_input=q,
        history=history
    )
    
    # Anpassa frågan för uppföljningar baserat på GPT-4o klassificering
    effective_question = q
    if is_followup and previous_grants and not wants_more:
        if followup_type == "single_item_reference":
            effective_question = (
                f"Användarens fråga: {q}\n\n"
                "🔄 UPPFÖLJNINGSFRÅGA - Refererar till EN specifik utlysning.\n"
                "Fokusera på den FÖRSTA/MEST RELEVANTA utlysningen i kontexten.\n\n"
                "📋 INSTRUKTIONER:\n"
                "- Svara KORT och DIREKT om DEN utlysningen\n"
                "- Lista INTE alla utlysningar - bara den som användaren frågar om\n"
                "- Om frågan är 'När stänger den?' → Ge deadline för DEN utlysningen\n"
                "- Om frågan är 'Hur ansöker jag?' → Ge ansökningsprocess för DEN utlysningen\n\n"
                "FORMAT:\n"
                "## [Utlysningsnamn]\n"
                "**Deadline:** [datum]\n"
                "[Kort svar på frågan]\n"
                "### 🔗 Länkar"
            )
        else:
            effective_question = (
                f"Användarens fråga: {q}\n\n"
                "🔄 UPPFÖLJNINGSFRÅGA - Gäller tidigare diskuterade utlysningar.\n"
                "Använd ENBART de utlysningar som finns i kontexten ovan.\n\n"
                "📋 INSTRUKTIONER:\n"
                "- Om frågan gäller deadline → visa deadline\n"
                "- Om frågan gäller behörighet → visa behörighetskrav\n"
                "- Om frågan gäller budget → visa budget/finansiering\n"
                "- Om frågan gäller ansökan → visa ansökningsprocess\n"
                "- Om frågan gäller rapportering → visa rapporteringskrav (om finns i kontext)\n\n"
                "Om flera utlysningar är relevanta, lista dem kortfattat.\n"
                "Om bara en är relevant, fokusera på den."
            )
    
    user_prompt = build_prompt(
        context=context,
        question=effective_question,
        sources=ordered_sources,
        intent_hint=intent_hint,
        user_input=q,
        history=history
    )
    
    if is_followup and previous_grants and wants_more:
        # Put exclusion note right before the context so LLM sees it last
        full_prompt = system_prompt + "\n\n" + user_prompt.replace(
            "CONTEXT:",
            conversational_context + "\n\nCONTEXT:"
        )
    else:
        full_prompt = system_prompt + "\n\n" + conversational_context + "\n\n" + user_prompt
    
    # Spara historik MED grant metadata för conversational awareness
    discussed_grants: List[Dict[str, Any]] = []
    if rows:
        # Save ALL grants currently shown to the user
        for row in rows:
            grant_info = {
                'title': row.get('title', ''),
                'source': row.get('source', ''),
                'url': row.get('url', ''),
                'deadline': row.get('deadline', '')
            }
            discussed_grants.append(grant_info)
    
    history.append({
        "role": "user",
        "content": q,
        "metadata": {
            "discussed_grants": discussed_grants,
            "domain_hint": domain_hint,
            "intent": intent
        }
    })
    save_chat_history(session_id, history)
    
    # Detect language from query
    detected_lang = detect_language(q)
    
    print(f"⚡ Streaming: intent={intent}, k={k}, ctx_len={len(context)}, lang={detected_lang}")
    
    return StreamingResponse(
        stream_llm(
            prompt=full_prompt,
            lang=detected_lang,  
            session_id=session_id,
            history=history,
            domain_hint=domain_hint,
            original_query=q,
            sources=ordered_sources
        ),
        media_type="text/event-stream"
    )