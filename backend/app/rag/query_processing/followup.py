"""
Follow-up Detection Module

Uses GPT-4o to intelligently detect if a query is a follow-up question.
"""

import json
from typing import List, Dict, Any
from openai import OpenAI

# OpenAI client for GPT-4o follow-up detection
openai_client = OpenAI()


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
        
    Examples:
        >>> detect_followup_with_gpt4o("när stänger den?", [...])
        (True, "single_item_reference", False, "Asking about deadline")
        
        >>> detect_followup_with_gpt4o("fler AI utlysningar?", [...])
        (True, "general_question", True, "Wants more grants in same topic")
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