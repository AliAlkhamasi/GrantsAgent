"""
Context Builder Module

Builds rich context from grant search results for LLM prompting.
"""

import json
from typing import List, Dict, Any


def extract_metadata_from_sections(section_chunks) -> Dict[str, str]:
    """
    Extraherar specifik metadata (ansökningsprocess, behörighet, budget) från section_chunks.
    
    Args:
        section_chunks: List of section dictionaries with heading and content
        
    Returns:
        Dictionary with extracted metadata by category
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
        
        # 🔍 DEBUG - visa alla headings
        if heading:
            print(f"[DBG] Section heading: {heading[:80]}")
        
        for meta_type, keyword_list in keywords.items():
            if any(kw in heading for kw in keyword_list):
                if metadata[meta_type]:
                    metadata[meta_type] += f"\n\n{content}"
                else:
                    metadata[meta_type] = content
                break
    
    # 🔍 DEBUG - visa vad som extraherades
    print(f"[DBG] Extracted lengths: eligibility={len(metadata['eligibility'])}, budget={len(metadata['budget'])}, app_process={len(metadata['application_process'])}, focus={len(metadata['focus_areas'])}")
    
    if metadata['eligibility']:
        print(f"[DBG] Eligibility content preview: {metadata['eligibility'][:200]}...")
        
    return metadata


def build_rich_context_v2(
    rows: List[Dict[str, Any]],
    query: str,
    max_length: int = 80000
) -> tuple[str, List[str]]:
    """
    Bygger rik kontext - trunkerar varje källa vid behov.
    Always use same max_sources for consistency.
    
    Args:
        rows: List of grant dictionaries from search
        query: Original user query
        max_length: Maximum total context length
        
    Returns:
        Tuple of (context_string, list_of_source_urls)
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