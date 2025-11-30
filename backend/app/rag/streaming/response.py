"""
Streaming Response Module

Handles Server-Sent Events streaming for LLM responses.
"""

import json
from typing import List, Optional

from app.core.cache import save_chat_history
from app.rag.llm import gpt4o_generate_stream


async def stream_llm(
    prompt: str,
    lang: str = "sv",
    session_id: Optional[str] = None,
    history=None,
    domain_hint: Optional[str] = None,
    original_query: Optional[str] = None,
    sources: Optional[List[str]] = None
):
    """
    Streamar tokens från LLM med Server-Sent Events.
    
    Args:
        prompt: Full prompt for LLM
        lang: Language code ('sv' or 'en')
        session_id: Session ID for chat history
        history: Conversation history
        domain_hint: Optional agency domain hint
        original_query: Original user query
        sources: List of source URLs to include in response
        
    Yields:
        Server-Sent Event formatted strings
    """
    full_response = ""
    
    # Send sources first if available
    if sources:
        sources_data = [
            {
                "source": url.split('/')[2].replace('www.', '') if '://' in url else 'unknown',
                "url": url
            }
            for url in sources
        ]
        yield f"data: {json.dumps({'sources': sources_data})}\n\n"
    
    # Stream LLM tokens
    for token in gpt4o_generate_stream(
        prompt=prompt,
        lang=lang,
        domain_hint=domain_hint,
        original_query=original_query
    ):
        full_response += token
        yield f"data: {json.dumps({'token': token})}\n\n"
    
    # Save to history if session provided
    if session_id and history is not None:
        history.append({"role": "assistant", "content": full_response})
        save_chat_history(session_id, history)
    
    # Send done signal
    yield f"data: {json.dumps({'done': True})}\n\n"