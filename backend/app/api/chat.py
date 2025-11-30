from __future__ import annotations

import json
import uuid
from typing import List, Dict, Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.core.cache import get_chat_history, save_chat_history
from app.rag.prompt import build_prompt, build_system_prompt
from app.rag.semantic_intent import is_relevant_query

from app.rag.query_processing import (
    detect_followup_with_gpt4o
)

from app.rag.query_processing.intelligent_understanding import (
    understand_query_with_gpt4o,
    get_domain_hint_from_understanding,
    should_apply_topic_filter,
    get_filter_mode_from_understanding
)

from app.rag.config import (
    detect_agency_from_domain,
    INTENT_HINTS,
    adjust_k_for_query
)

from app.rag.retrieval import (
    fetch_calls_by_urls,
    apply_topic_filter,
    log_topic_filter_results,
    build_rich_context_v2
)

from app.rag.query_processing.spell_correction import correct_spelling
from app.rag.retrieval.hybrid_search import hybrid_search
from app.rag.retrieval.reranker import rerank_results

from app.rag.streaming import stream_llm

router = APIRouter()


@router.post("/stream")
async def chat_stream(request: Request):
    """
    Main endpoint för chat-streaming.
    
    Flow:
    1. Parse request
    2. Spell correction (GPT-4o)
    3. ML Query Understanding (GPT-4o) - Language, Intent, Topics, Agencies
    4. Get history
    5. Follow-up detection (GPT-4o)
    6. Hybrid search (Vector + FTS + Fuzzy) + Reranking
    7. ML-based topic filtering
    8. Build context
    9. Stream LLM response
    """
    data = await request.json()
    q: str = data.get("message", "").strip()
    session_id: str = data.get("session_id") or str(uuid.uuid4())
    domain_hint: Optional[str] = data.get("domain_hint")
    
    if not q:
        async def empty_stream():
            yield f"data: {json.dumps({'error': 'Empty query'})}\n\n"
        return StreamingResponse(empty_stream(), media_type="text/event-stream")
    
    print(f"\n{'='*80}")
    print(f"🔍 NEW QUERY: {q}")
    print(f"📝 Session: {session_id}")
    print(f"🏢 Domain hint (from request): {domain_hint or 'None'}")
    print(f"{'='*80}\n")
    
    corrected_q, was_corrected = correct_spelling(q)
    if was_corrected:
        print(f"✨ Using spell-corrected query: '{corrected_q}'")
        q = corrected_q 
    

    # detect_domain_hint(), expand_query_with_synonyms(), etc.
    query_understanding = understand_query_with_gpt4o(q)
    
    # Extract what we need
    detected_lang = query_understanding["language"]
    topic_words = query_understanding["topics"]
    intent = query_understanding["intent"]
    search_terms = query_understanding["search_terms"]
    
    # Get domain hint from agencies if not provided
    if not domain_hint:
        domain_hint = get_domain_hint_from_understanding(query_understanding)
    
    print(f"🎯 Intent: {intent}")
    
    # History
    history = get_chat_history(session_id) or []
    
    # Follow-up detection with GPT-4o (run BEFORE relevance check)
    is_followup, followup_type, wants_more, reasoning = detect_followup_with_gpt4o(q, history)
    
    print(f"🔄 Follow-up: {is_followup} (type={followup_type}, wants_more={wants_more})")
    if is_followup:
        print(f"   💭 Reasoning: {reasoning}")
    
    if not is_followup and not is_relevant_query(q):
        irrelevant_msg = (
            "Tyvärr kan jag bara hjälpa till med frågor om forskningsutlysningar och "
            "finansiering. Ställ gärna en fråga om bidrag, utlysningar, eller finansiering!"
        )
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": irrelevant_msg})
        save_chat_history(session_id, history)
        
        async def irrelevant_stream():
            yield f"data: {json.dumps({'token': irrelevant_msg})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        
        return StreamingResponse(irrelevant_stream(), media_type="text/event-stream")
    
    # Extract previously discussed grants from history
    previous_grants: List[Dict[str, Any]] = []
    previous_urls: List[str] = []
    
    if is_followup and history:
        for msg in reversed(history):
            metadata = msg.get("metadata", {})
            discussed = metadata.get("discussed_grants", [])
            if discussed:
                previous_grants.extend(discussed)
                previous_urls.extend([g.get('url') for g in discussed if g.get('url')])
        
        if previous_grants:
            print(f"📚 Found {len(previous_grants)} previously discussed grants in history")
    
    print(f"📌 Topics (from ML): {topic_words}")

    
    # Adjust k based on query complexity
    base_k = 20
    k = adjust_k_for_query(q, base_k=base_k)
    print(f"🔢 Results limit: k={k}")
    
    # RETRIEVAL STRATEGY
    rows: List[Dict[str, Any]] = []
    
    if is_followup and not wants_more and previous_urls:
        # Detail question about previously shown grants
        print(f"🔍 Fetching previously discussed grants by URLs...")
        rows = fetch_calls_by_urls(previous_urls)
        print(f"✅ Retrieved {len(rows)} calls from previous discussion")
    
    elif is_followup and wants_more and previous_urls:
        # User wants MORE grants - do new search but exclude previous ones
        print(f"🔍 User wants MORE grants - searching with hybrid search + reranking...")
        
        all_results = hybrid_search(
            query=q,
            k=k * 3,  # Get extra candidates for reranking
            domain_hint=domain_hint
        )
        
        # 🧠 ML-GUIDED RERANKING DECISION (wants_more path)
        confidence = query_understanding.get('confidence', 0)
        has_topics = len(topic_words) > 0
        
        if has_topics and confidence >= 0.6:
            # High ML confidence + clear topics → trust vector search
            print(f"⚡ High ML confidence ({confidence:.2f}) + topics={topic_words}")
            print(f"   → Trusting vector search, skipping reranker")
            all_results = all_results[:k * 2]
        else:
            # Lower confidence or no topics → use reranker
            print(f"⚡ ML confidence {confidence:.2f} or no topics → using reranker")
            all_results = rerank_results(
                query=q,
                results=all_results,
                top_k=k * 2  # Get extra to ensure enough after exclusion
            )
        
        # debug log after rerank
        print(f"\n{'='*80}")
        print(f"🔍 DEBUG: AFTER RERANK - TOP 30 CANDIDATES:")
        print(f"{'='*80}")
        for i, grant in enumerate(all_results[:30], 1):
            title = grant.get('title', '')
            has_ai = 'ai' in title.lower() or 'artificial' in title.lower()
            marker = "🔥 AI!" if has_ai else ""
            print(f"  {i}. [{grant.get('source', '?')}] {title[:70]}... {marker}")
        print(f"{'='*80}\n")
        
        # Exclude previously shown grants
        excluded_urls = set(previous_urls)
        
        print(f"\n{'='*80}")
        print(f"🚫 DEBUG: EXCLUDING {len(excluded_urls)} PREVIOUSLY SHOWN GRANTS:")
        print(f"{'='*80}")
        for i, grant in enumerate(previous_grants[:10], 1):
            print(f"  {i}. {grant.get('title', '')[:70]}...")
        if len(previous_grants) > 10:
            print(f"  ... and {len(previous_grants) - 10} more")
        print(f"{'='*80}\n")
        
        rows = [r for r in all_results if r.get('url') not in excluded_urls]
        print(f"🚫 Excluded {len(all_results) - len(rows)} previously shown grants")
        print(f"✅ {len(rows)} NEW grants after exclusion")
        
        rows = rows[:k]  # Limit to k new results
    
    else:
        # New query - hybrid search with ML-guided reranking decision
        print(f"🔍 New query - performing HYBRID SEARCH + RERANKING...")
        
        candidate_results = hybrid_search(
            query=q,
            k=k * 3,  # Get more candidates for reranking
            domain_hint=domain_hint
        )
        

        confidence = query_understanding.get('confidence', 0)
        has_topics = len(topic_words) > 0
        
        if has_topics and confidence >= 0.6:
            # High ML confidence + clear topics → trust vector search
            print(f"⚡ High ML confidence ({confidence:.2f}) + topics={topic_words}")
            print(f"   → Trusting vector search, skipping reranker")
            rows = candidate_results[:k]
        else:
            # Lower confidence or no topics → use reranker
            print(f"⚡ ML confidence {confidence:.2f} or no topics → using reranker")
            rows = rerank_results(
                query=q,
                results=candidate_results,
                top_k=k
            )
        
        print(f"\n{'='*80}")
        print(f"🔍 DEBUG: AFTER RERANK - TOP 20 CANDIDATES:")
        print(f"{'='*80}")
        for i, grant in enumerate(rows[:20], 1):
            title = grant.get('title', '')
            has_ai = 'ai' in title.lower() or 'artificial' in title.lower()
            marker = "🔥 AI!" if has_ai else ""
            print(f"  {i}. [{grant.get('source', '?')}] {title[:70]}... {marker}")
        print(f"{'='*80}\n")
        
        print(f"✅ Final results after hybrid search + reranking: {len(rows)} grants")
    
    # Before topic filter
    if should_apply_topic_filter(query_understanding) and topic_words:
        print(f"\n{'='*80}")
        print(f"🔍 DEBUG: BEFORE TOPIC FILTER")
        print(f"{'='*80}")
        print(f"Total grants: {len(rows)}")
        print(f"Topics to match: {topic_words}")
        print(f"Filter mode will be: {get_filter_mode_from_understanding(query_understanding)}")
        print(f"\nGrants with AI in title:")
        ai_grants = [g for g in rows if 'ai' in g.get('title', '').lower() or 'artificial' in g.get('title', '').lower()]
        for i, grant in enumerate(ai_grants[:10], 1):
            print(f"  {i}. {grant.get('title', '')[:70]}...")
        if not ai_grants:
            print(f"  (None found)")
        print(f"{'='*80}\n")
        
        print(f"\n🎯 Applying topic filter based on ML understanding...")
        
        original_count = len(rows)
        
        filter_mode = get_filter_mode_from_understanding(query_understanding)
        
        print(f"🔧 Filter mode: {filter_mode}")
        print(f"📊 Before filter: {original_count} grants")
        
        rows = apply_topic_filter(
            calls=rows,
            topic_words=topic_words,
            mode=filter_mode
        )
        
        log_topic_filter_results(
            original_count=original_count,
            filtered_calls=rows,
            topic_words=topic_words,
            mode=filter_mode
        )
    
    # Handle zero results
    if not rows:
        print("⚠️ No results found")
        
        # Use ML-detected language
        is_swedish = detected_lang == "sv"
        
        # Build informative zero-result message
        topic_text = ", ".join(topic_words) if topic_words else "detta område"
        agency_name = detect_agency_from_domain(domain_hint) if domain_hint else None
        
        if is_followup and wants_more and previous_grants:
            # No MORE results (user already saw some)
            if is_swedish:
                if agency_name:
                    msg = f"Det finns inga fler utlysningar om {topic_text} hos {agency_name} utöver de du redan sett."
                else:
                    msg = f"Det finns inga fler utlysningar om {topic_text} utöver de vi redan tittat på."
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