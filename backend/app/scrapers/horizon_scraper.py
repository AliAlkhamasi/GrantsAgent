"""
Horizon Europe Scraper
- Budget parsing (string → int)
- call_id unique constraint (no duplicates)
- section_chunks extraction
- HTML CLEANING in eligibility 
- Takes ~10 minutes for all 12,000 calls!
"""

import requests
import time
import json
import re
from datetime import datetime
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup

from app.db.db import get_connection

API_URL = "https://api.tech.ec.europa.eu/search-api/prod/rest/search"
TOPIC_BASE = "https://ec.europa.eu/info/funding-tenders/opportunities/portal/screen/opportunities/topic-details"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
}

STATUS_OPEN = '31094501'
STATUS_FORTHCOMING = '31094502'
VALID_STATUSES = [STATUS_OPEN, STATUS_FORTHCOMING]

EXCLUDE_KEYWORDS = [
    'military', 'defence', 'defense', 'armament', 'warfare',
    'nuclear weapons', 'atomic weapons',
    'mars colonization', 'lunar base', 'asteroid mining',
]


def parse_budget_overview(budget_str: str) -> Dict[str, Any]:
    """
    Parses budgetOverview JSON (handles both string and int!)
    """
    try:
        budget_data = json.loads(budget_str)
        topic_map = budget_data.get('budgetTopicActionMap', {})
        
        total_budget = 0
        expected_grants_total = 0
        action_types = []
        budget_per_project = []
        
        for topic_id, actions in topic_map.items():
            for action_info in actions:
                # Action type (RIA/IA/CSA)
                action_text = action_info.get('action', '')
                if 'HORIZON-RIA' in action_text:
                    action_type = 'Research and Innovation Action (RIA)'
                elif 'HORIZON-IA' in action_text:
                    action_type = 'Innovation Action (IA)'
                elif 'HORIZON-CSA' in action_text:
                    action_type = 'Coordination and Support Action (CSA)'
                else:
                    action_type = action_text
                
                if action_type not in action_types:
                    action_types.append(action_type)
                
                #Budget, handle both string and int.
                budget_year_map = action_info.get('budgetYearMap', {})
                for year, amount in budget_year_map.items():
                    try:
                        if isinstance(amount, str):
                            amount = int(amount)
                        elif not isinstance(amount, (int, float)):
                            continue
                        total_budget += amount
                    except (ValueError, TypeError):
                        continue
                
                #Expected grants, handle string.
                expected_grants = action_info.get('expectedGrants', 0)
                try:
                    if isinstance(expected_grants, str):
                        expected_grants = int(expected_grants)
                    elif not isinstance(expected_grants, (int, float)):
                        expected_grants = 0
                    expected_grants_total += expected_grants
                except (ValueError, TypeError):
                    pass
                
                #Budget per project, handle string.
                min_contrib = action_info.get('minContribution', 0)
                max_contrib = action_info.get('maxContribution', 0)
                
                try:
                    if isinstance(min_contrib, str):
                        min_contrib = int(min_contrib)
                    if isinstance(max_contrib, str):
                        max_contrib = int(max_contrib)
                except (ValueError, TypeError):
                    min_contrib = 0
                    max_contrib = 0
                
                if min_contrib or max_contrib:
                    budget_per_project.append({
                        'min': min_contrib,
                        'max': max_contrib
                    })
        
        return {
            'total_budget': total_budget,
            'expected_grants': expected_grants_total,
            'action_types': action_types,
            'budget_per_project': budget_per_project,
        }
    
    except Exception as e:
        return {}


def extract_funding_rate(action_type: str) -> str:
    """Returns funding rate based on action type"""
    if 'RIA' in action_type or 'IA' in action_type:
        return "70% for-profit, 100% non-profit"
    elif 'CSA' in action_type:
        return "100% for all"
    return "Check official documentation"


def extract_section_chunks(metadata: Dict[str, Any], budget_info: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Extracts structured section_chunks from Horizon metadata.
    Each chunk has: {"heading": str, "content": str}
    """
    chunks = []
    
    # === 1. BUDGET & FINANCING SECTION ===
    if budget_info and budget_info.get('total_budget'):
        budget_parts = []
        
        total_budget = budget_info['total_budget']
        budget_millions = total_budget / 1_000_000
        budget_parts.append(f"Total Budget: €{budget_millions:.1f} million")
        
        if budget_info.get('expected_grants'):
            budget_parts.append(f"Expected Projects: {budget_info['expected_grants']}")
        
        if budget_info.get('budget_per_project'):
            for bp in budget_info['budget_per_project']:
                min_m = bp['min'] / 1_000_000
                max_m = bp['max'] / 1_000_000
                if min_m == max_m and min_m > 0:
                    budget_parts.append(f"Budget per Project: €{min_m:.1f} million")
                elif min_m > 0 or max_m > 0:
                    budget_parts.append(f"Budget per Project: €{min_m:.1f}-{max_m:.1f} million")
        
        if budget_info.get('action_types'):
            action_types_str = ', '.join(budget_info['action_types'])
            budget_parts.append(f"Action Type: {action_types_str}")
            
            funding_rate = extract_funding_rate(budget_info['action_types'][0])
            budget_parts.append(f"Funding Rate: {funding_rate}")
        
        if budget_parts:
            chunks.append({
                "heading": "Budget & Financing",
                "content": '\n'.join(budget_parts)
            })
    
    # === 2. ELIGIBILITY & CONDITIONS SECTION ===
    topic_conditions = metadata.get('topicConditions', [])
    if topic_conditions and isinstance(topic_conditions, list) and len(topic_conditions) > 0:
        conditions_text = ' '.join(topic_conditions) if isinstance(topic_conditions[0], str) else str(topic_conditions)
        if conditions_text and len(conditions_text) > 50:
            soup = BeautifulSoup(conditions_text, 'html.parser')
            clean_text = soup.get_text(separator=' ', strip=True)
            clean_text = re.sub(r'\s+', ' ', clean_text).strip()
            
            chunks.append({
                "heading": "Eligibility & Conditions",
                "content": clean_text[:2000]
            })
    
    # === 3. SCOPE & EXPECTED OUTCOMES SECTION ===
    description_byte = metadata.get('descriptionByte', [])
    if description_byte:
        desc_byte_text = description_byte[0] if isinstance(description_byte, list) else str(description_byte)
        if desc_byte_text and len(desc_byte_text) > 100:
            soup = BeautifulSoup(desc_byte_text, 'html.parser')
            
            found_sections = False
            
            # Look for "Expected Outcome"
            for heading in soup.find_all(['h2', 'h3', 'h4', 'strong', 'b']):
                heading_text = heading.get_text(strip=True).lower()
                if 'expected outcome' in heading_text:
                    content_parts = []
                    for sibling in heading.find_next_siblings():
                        if sibling.name in ['h2', 'h3', 'h4']:
                            break
                        text = sibling.get_text(' ', strip=True)
                        if text and len(text) > 20:
                            content_parts.append(text)
                    
                    if content_parts:
                        chunks.append({
                            "heading": "Expected Outcome",
                            "content": '\n\n'.join(content_parts[:3])[:2500]
                        })
                        found_sections = True
            
            # Look for "Scope"
            for heading in soup.find_all(['h2', 'h3', 'h4', 'strong', 'b']):
                heading_text = heading.get_text(strip=True).lower()
                if heading_text == 'scope':
                    content_parts = []
                    for sibling in heading.find_next_siblings():
                        if sibling.name in ['h2', 'h3', 'h4']:
                            break
                        text = sibling.get_text(' ', strip=True)
                        if text and len(text) > 20:
                            content_parts.append(text)
                    
                    if content_parts:
                        chunks.append({
                            "heading": "Scope",
                            "content": '\n\n'.join(content_parts[:5])[:3500]
                        })
                        found_sections = True
            
            # If no specific sections found, use all text
            if not found_sections:
                clean_text = soup.get_text(' ', strip=True)
                clean_text = re.sub(r'\s+', ' ', clean_text)
                if len(clean_text) > 100:
                    chunks.append({
                        "heading": "Scope & Expected Outcomes",
                        "content": clean_text[:3000]
                    })
    
    # === 4. DESTINATION/PROGRAM DESCRIPTION ===
    destination_desc = metadata.get('destinationDescription', '')
    if isinstance(destination_desc, list):
        destination_desc = ' '.join(destination_desc) if destination_desc else ''
    
    if destination_desc and len(destination_desc) > 100:
        clean_dest = re.sub(r'\s+', ' ', destination_desc).strip()
        chunks.append({
            "heading": "Program Context",
            "content": clean_dest[:2000]
        })
    
    # === 5. GENERAL DESCRIPTION (as fallback) ===
    if len(chunks) < 2:
        description = metadata.get('description', '') or metadata.get('summary', '')
        if isinstance(description, list):
            description = ' '.join(description) if description else ''
        
        if description and len(description) > 100:
            soup = BeautifulSoup(description, 'html.parser')
            clean_text = soup.get_text(' ', strip=True)
            clean_text = re.sub(r'\s+', ' ', clean_text)
            
            if len(clean_text) > 100:
                chunks.append({
                    "heading": "Description",
                    "content": clean_text[:2500]
                })
    
    # === 6. KEYWORDS (if substantial) ===
    keywords = metadata.get('keywords', [])
    if keywords and len(keywords) > 5:
        keywords_str = ', '.join(keywords[:30])
        chunks.append({
            "heading": "Keywords",
            "content": keywords_str
        })
    
    return chunks


def build_rich_description(metadata: Dict[str, Any], budget_info: Dict[str, Any]) -> str:
    """
    Builds complete structured description (kept for backward compatibility)
    """
    sections = []
    
    # === 1. CALL ID & PROGRAM ===
    call_id = metadata.get('identifier', '')
    if isinstance(call_id, list):
        call_id = call_id[0] if call_id else ''
    
    call_title = metadata.get('callTitle', '')
    if isinstance(call_title, list):
        call_title = call_title[0] if call_title else ''
    
    if call_id:
        sections.append(f"# {call_id}\n")
    if call_title:
        sections.append(f"**Call:** {call_title}\n")
    
    # === 2. STATUS & DEADLINE ===
    deadline = metadata.get('deadlineDate')
    if deadline:
        if isinstance(deadline, list):
            deadline = deadline[0]
        if isinstance(deadline, (int, float)):
            deadline_date = datetime.fromtimestamp(deadline / 1000).strftime('%Y-%m-%d')
            sections.append(f"**Deadline:** {deadline_date}")
    
    start_date = metadata.get('startDate')
    if start_date:
        if isinstance(start_date, (int, float)):
            start_str = datetime.fromtimestamp(start_date / 1000).strftime('%Y-%m-%d')
            sections.append(f"**Opening date:** {start_str}")
    
    status = metadata.get('status', '')
    if status:
        if isinstance(status, list):
            status = status[0]
        sections.append(f"**Status:** {status}")
    
    # === 3. BUDGET & FINANCING ===
    if budget_info:
        sections.append("\n## BUDGET & FINANCING\n")
        
        if budget_info.get('total_budget'):
            budget_eur = budget_info['total_budget']
            budget_millions = budget_eur / 1_000_000
            sections.append(f"**Total Budget:** €{budget_millions:.1f} million")
        
        if budget_info.get('expected_grants'):
            sections.append(f"**Expected Projects:** {budget_info['expected_grants']}")
        
        if budget_info.get('budget_per_project'):
            for bp in budget_info['budget_per_project']:
                min_m = bp['min'] / 1_000_000
                max_m = bp['max'] / 1_000_000
                if min_m == max_m:
                    sections.append(f"**Budget per Project:** €{min_m:.1f} million")
                else:
                    sections.append(f"**Budget per Project:** €{min_m:.1f}-{max_m:.1f} million")
        
        if budget_info.get('action_types'):
            action_types_str = ', '.join(budget_info['action_types'])
            sections.append(f"**Action Type:** {action_types_str}")
            
            funding_rate = extract_funding_rate(budget_info['action_types'][0])
            sections.append(f"**Funding Rate:** {funding_rate}")
    
    # === 4. ELIGIBILITY ===
    topic_conditions = metadata.get('topicConditions', [])
    if topic_conditions and isinstance(topic_conditions, list) and len(topic_conditions) > 0:
        conditions_text = ' '.join(topic_conditions) if isinstance(topic_conditions[0], str) else str(topic_conditions)
        if conditions_text and len(conditions_text) > 50:
            sections.append("\n## ELIGIBILITY & CONDITIONS\n")
            # Clean HTML here too
            soup = BeautifulSoup(conditions_text, 'html.parser')
            clean_text = soup.get_text(separator=' ', strip=True)
            sections.append(clean_text[:1500])
    
    # === 5. SCOPE ===
    description_byte = metadata.get('descriptionByte', [])
    if description_byte:
        desc_byte_text = description_byte[0] if isinstance(description_byte, list) else str(description_byte)
        if desc_byte_text and len(desc_byte_text) > 100:
            clean_text = re.sub(r'<[^>]+>', ' ', desc_byte_text)
            clean_text = re.sub(r'\s+', ' ', clean_text).strip()
            sections.append("\n## SCOPE & EXPECTED OUTCOMES\n")
            sections.append(clean_text[:3000])
    
    destination_desc = metadata.get('destinationDescription', '')
    if isinstance(destination_desc, list):
        destination_desc = ' '.join(destination_desc) if destination_desc else ''
    
    if destination_desc and len(destination_desc) > 100:
        if not description_byte:
            sections.append("\n## SCOPE & EXPECTED OUTCOMES\n")
        sections.append(destination_desc[:3000])
    
    description = metadata.get('description', '') or metadata.get('summary', '')
    if isinstance(description, list):
        description = ' '.join(description) if description else ''
    
    if description and len(description) > 100:
        if not destination_desc and not description_byte:
            sections.append("\n## PROJECT SCOPE\n")
        sections.append(description[:2000])
    
    keywords = metadata.get('keywords', [])
    if keywords and len(keywords) > 0:
        keywords_str = ', '.join(keywords[:20])
        sections.append(f"\n**Keywords:** {keywords_str}")
    
    priorities = metadata.get('crossCuttingPriorities', [])
    if priorities and len(priorities) > 0:
        priorities_str = ', '.join(priorities[:10])
        sections.append(f"\n**Cross-cutting Priorities:** {priorities_str}")
    
    return '\n'.join(sections)


def fetch_horizon_calls_from_api(max_pages: int = 100) -> List[Dict[str, Any]]:
    """
    Fetches all Horizon calls from the official API.
    """
    all_calls = []
    skipped_stats = {
        'no_call_id': 0,
        'short_description': 0,
        'excluded_keywords': 0,
        'other_error': 0,
    }
    
    print(f"🚀 Fetching Horizon Europe calls from API...")
    print(f"   Statuses: Open + Forthcoming")
    print(f"   Max pages: {max_pages}")
    
    query = {
        "bool": {
            "must": [
                {"terms": {"type": ["1", "2"]}},
                {"terms": {"status": VALID_STATUSES}},
                {"term": {"programmePeriod": "2021 - 2027"}},
                {"terms": {"frameworkProgramme": ["43108390"]}},
            ]
        }
    }
    
    for page in range(1, max_pages + 1):
        if page % 10 == 0:
            print(f"   Page {page}/{max_pages} - {len(all_calls)} calls so far...")
        
        params = {
            "apiKey": "SEDIA",
            "text": "***",
            "pageSize": "50",
            "pageNumber": str(page)
        }
        
        try:
            resp = requests.post(
                API_URL,
                params=params,
                files={
                    "query": ("blob", json.dumps(query), "application/json"),
                    "language": ("blob", json.dumps(["en"]), "application/json"),
                    "sort": ("blob", json.dumps({"field": "sortStatus", "order": "ASC"}), "application/json"),
                },
                timeout=30
            )
            resp.raise_for_status()
            
            data = resp.json()
            results = data.get('results', [])
            
            if not results:
                print(f"   ℹ️ No more calls on page {page}")
                break
            
            calls_on_page = 0
            
            for item in results:
                try:
                    metadata = item.get('metadata', {})
                    
                    # Title
                    title = metadata.get('title', '') or item.get('title', '')
                    if isinstance(title, list):
                        title = title[0] if title else ''
                    
                    # Call ID
                    call_id = metadata.get('identifier', '')
                    if isinstance(call_id, list):
                        call_id = call_id[0] if call_id else ''
                    
                    if not call_id or len(call_id) < 5:
                        skipped_stats['no_call_id'] += 1
                        continue
                    
                    # Deadline
                    deadline = metadata.get('deadlineDate')
                    if deadline:
                        if isinstance(deadline, list):
                            deadline = deadline[0] if deadline else None
                        if isinstance(deadline, (int, float)):
                            deadline = datetime.fromtimestamp(deadline / 1000).strftime('%Y-%m-%d')
                    
                    # Budget parsing
                    budget_overview_str = metadata.get('budgetOverview', [''])[0] if metadata.get('budgetOverview') else ''
                    budget_info = parse_budget_overview(budget_overview_str) if budget_overview_str else {}
                    
                    # Build description (for backward compatibility)
                    description = build_rich_description(metadata, budget_info)
                    
                    # Extract section_chunks
                    section_chunks = extract_section_chunks(metadata, budget_info)
                    
                    if not description or len(description) < 200:
                        skipped_stats['short_description'] += 1
                        continue
                    
                    url = f"{TOPIC_BASE}/{call_id}"
                    
                    # Filter excluded keywords
                    full_text = f"{title} {description}"
                    if any(kw.lower() in full_text.lower() for kw in EXCLUDE_KEYWORDS):
                        skipped_stats['excluded_keywords'] += 1
                        continue
                    
                    all_calls.append({
                        'id': call_id,
                        'title': title,
                        'description': description,
                        'url': url,
                        'deadline': deadline,
                        'budget_info': budget_info,
                        'section_chunks': section_chunks,
                    })
                    calls_on_page += 1
                
                except Exception as e:
                    skipped_stats['other_error'] += 1
                    continue
            
            print(f"   ✅ Found {calls_on_page} calls on page {page}")
            
            if calls_on_page == 0:
                break
            
            time.sleep(0.3)
            
        except Exception as e:
            print(f"   ⚠️ Error on page {page}: {e}")
            break
    
    print(f"\n📊 Total: {len(all_calls)} calls found")
    
    if len(all_calls) > 0:
        print(f"\n⏭️  SKIPPED CALLS:")
        print(f"   • No call ID: {skipped_stats['no_call_id']}")
        print(f"   • Short description (<200 chars): {skipped_stats['short_description']}")
        print(f"   • Excluded keywords: {skipped_stats['excluded_keywords']}")
        print(f"   • Other errors: {skipped_stats['other_error']}")
        total_skipped = sum(skipped_stats.values())
        print(f"   TOTAL SKIPPED: {total_skipped}")
        print(f"   KEPT: {len(all_calls)} ({len(all_calls)/(len(all_calls)+total_skipped)*100:.1f}%)")
        
        #Show section_chunks stats
        with_chunks = sum(1 for c in all_calls if c.get('section_chunks'))
        avg_chunks = sum(len(c.get('section_chunks', [])) for c in all_calls) / len(all_calls) if all_calls else 0
        print(f"\n🎯 SECTION_CHUNKS STATS:")
        print(f"   • Calls with section_chunks: {with_chunks}/{len(all_calls)} ({with_chunks/len(all_calls)*100:.1f}%)")
        print(f"   • Average chunks per call: {avg_chunks:.1f}")
    
    return all_calls


def upsert_horizon_call(call: Dict[str, Any]) -> None:
    """
    Saves section_chunks to database.
    """
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("""
            INSERT INTO calls (source, title, description, url, deadline, taxonomy_tags, call_id, section_chunks)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """, (
            'horizon',
            call['title'],
            call.get('description', ''),
            call['url'],
            call.get('deadline'),
            ['horizon'],
            call['id'],
            json.dumps(call.get('section_chunks', [])),
        ))
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def scrape_horizon_api(max_pages: int = 100):
    """API-based scraping"""
    print("="*70)
    print("🚀 HORIZON EUROPE SCRAPER")
    print("="*70)
    print("✅ Budget parsing fixed (string → int)")
    print("✅ call_id unique constraint (no duplicates)")
    print("✅ section_chunks extraction")
    print("✅ HTML cleaning in eligibility")
    print(f"Max pages: {max_pages}")
    print("⚡ Takes ~10 minutes for all horizon calls!")
    print()
    
    calls = fetch_horizon_calls_from_api(max_pages=max_pages)
    
    if not calls:
        print("❌ No calls found!")
        return
    
    print(f"\n✅ Found {len(calls)} calls")
    print(f"\n💾 Saving to database...")
    
    saved_count = 0
    with_budget = 0
    with_action_type = 0
    with_chunks = 0
    
    for i, call in enumerate(calls, 1):
        if i % 50 == 0:
            print(f"   [{i}/{len(calls)}] Saved {saved_count}...")
        
        if call.get('budget_info', {}).get('total_budget'):
            with_budget += 1
        if call.get('budget_info', {}).get('action_types'):
            with_action_type += 1
        if call.get('section_chunks'):
            with_chunks += 1
        
        try:
            upsert_horizon_call(call)
            saved_count += 1
        except Exception as e:
            print(f"   ❌ [{i}] Failed to save {call.get('id', 'unknown')}: {str(e)[:100]}")
        
        time.sleep(0.1)
    
    print("\n" + "="*70)
    print(f"✅ DONE!")
    print(f"📊 Saved: {saved_count} calls")
    if saved_count > 0:
        print(f"💰 With budget info: {with_budget} ({with_budget/saved_count*100:.1f}%)")
        print(f"🎯 With action type: {with_action_type} ({with_action_type/saved_count*100:.1f}%)")
        print(f"🚀 With section_chunks: {with_chunks} ({with_chunks/saved_count*100:.1f}%)")
        print(f"⚡ Total time: ~{saved_count * 0.5 / 60:.0f} minutes")
    else:
        print("⚠️ No calls saved! Check SQL errors above.")
    print("\n📜 Next step:")
    print("   python -m app.embeddings.generate_embeddings")
    print("="*70)


def test_horizon_scraper():
    """Test the scraper on 1 page."""
    print("🧪 TEST MODE - 1 page (50 calls)")
    scrape_horizon_api(max_pages=1)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        test_horizon_scraper()
    else:
        scrape_horizon_api(max_pages=250)