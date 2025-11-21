"""
Energimyndigheten Scraper.

Features:
- Extracts section_chunks (Budget, Eligibility, Scope, Dates)
- Fetches active (Pågående) and upcoming (Kommande) calls
- Uses Playwright for JavaScript-rendered content
"""

import time
import re
import json
from datetime import datetime, date
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

try:
    from app.db.db import get_connection
except ImportError:
    from db.db import get_connection


BASE_URL = "https://www.energimyndigheten.se"
LIST_URL = f"{BASE_URL}/utlysningar/"
HEADERS = {"User-Agent": "Mozilla/5.0"}

SWEDISH_MONTHS = {
    "januari": 1, "februari": 2, "mars": 3, "april": 4, "maj": 5,
    "juni": 6, "juli": 7, "augusti": 8, "september": 9,
    "oktober": 10, "november": 11, "december": 12
}


def swedish_date_to_iso(text: str) -> Optional[str]:
    """Convert Swedish date format or ISO format to ISO format (YYYY-MM-DD)."""
    if not text:
        return None
    
    t = text.strip()
    
    # Already in ISO format
    if re.match(r"^\d{4}-\d{2}-\d{2}$", t):
        return t
    
    # Swedish format: "15 mars 2025"
    t_lower = t.lower()
    m = re.search(r"(\d{1,2})\s+([a-zåäö]+)\s+(\d{4})", t_lower)
    if m:
        day, month_name, year = int(m.group(1)), m.group(2), int(m.group(3))
        month = SWEDISH_MONTHS.get(month_name)
        if month:
            try:
                return datetime(year, month, day).strftime("%Y-%m-%d")
            except ValueError:
                pass
    
    return None


def is_deadline_valid(deadline_str: Optional[str]) -> bool:
    """Check if deadline is in the future."""
    if not deadline_str:
        return True
    try:
        deadline_date = datetime.strptime(deadline_str, "%Y-%m-%d").date()
        return deadline_date >= date.today()
    except:
        return True


def guess_tags(title: str, desc: str) -> List[str]:
    """Generate relevant tags based on keywords in title and description."""
    KEYWORD_TAGS = {
        "energi": "energi",
        "förnybar": "förnybar energi",
        "klimat": "klimat",
        "batteri": "batterier",
        "sol": "solenergi",
        "vind": "vindkraft",
        "innovation": "innovation",
        "industri": "industri",
        "elektrifi": "elektrifiering",
        "omställning": "omställning",
    }
    text = f"{title} {desc}".lower()
    return [tag for k, tag in KEYWORD_TAGS.items() if k in text]


def fetch_calls_playwright() -> List[Dict[str, Any]]:
    """Fetch call listings using Playwright to handle JavaScript content."""
    print(f"Starting Playwright for Energimyndigheten...")
    calls = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            print(f"   Loading {LIST_URL}...")
            page.goto(LIST_URL, timeout=60000, wait_until='domcontentloaded')

            try:
                page.wait_for_selector("a[href*='/utlysningar/']", timeout=15000)
                print("   Page loaded successfully")
            except PlaywrightTimeout:
                print("   Timeout during loading, continuing anyway")

            # Scroll to load all calls
            print("   Scrolling to load all calls...")
            last_height = 0
            no_change_count = 0
            
            for i in range(15):
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                time.sleep(1.5)
                
                new_height = page.evaluate("document.body.scrollHeight")
                
                if new_height == last_height:
                    no_change_count += 1
                    if no_change_count >= 2:
                        print(f"   Scrolling complete after {i+1} attempts")
                        break
                else:
                    no_change_count = 0
                
                last_height = new_height
            
            time.sleep(2)
            html = page.content()
            browser.close()

        soup = BeautifulSoup(html, "lxml")
        
        print("   Fetching from 'Aktuella' and 'Nära stängning' tabs...")
        
        # Get calls from both active tabs
        aktuella_items = soup.select("#proc-list-container-created li a.list-item")
        print(f"   'Aktuella': {len(aktuella_items)} calls")
        
        deadline_items = soup.select("#proc-list-container-deadline li a.list-item")
        print(f"   'Nära stängning': {len(deadline_items)} calls")
        
        # Combine both (use dict to avoid duplicates by URL)
        all_items_dict = {}
        
        for item in deadline_items:
            href = item.get("href")
            if href and href.startswith("/utlysningar/") and href != "/utlysningar/":
                full_url = urljoin(BASE_URL, href)
                all_items_dict[full_url] = item
        
        for item in aktuella_items:
            href = item.get("href")
            if href and href.startswith("/utlysningar/") and href != "/utlysningar/":
                full_url = urljoin(BASE_URL, href)
                if full_url not in all_items_dict:
                    all_items_dict[full_url] = item
        
        print(f"   Total unique calls: {len(all_items_dict)}")

        seen = set()
        for full_url, item in all_items_dict.items():
            if full_url in seen:
                continue
            seen.add(full_url)
            
            title_elem = item.select_one(".list-item-title")
            title = title_elem.get_text(strip=True) if title_elem else ""
            
            deadline = None
            date_elem = item.select_one(".list-item-date .text")
            if date_elem:
                date_text = date_elem.get_text(strip=True)
                if 'stänger' in date_text.lower():
                    match = re.search(r'(\d{1,2})\s+([a-zåäö]+)\s+(\d{4})', date_text, re.IGNORECASE)
                    if match:
                        deadline = swedish_date_to_iso(match.group(0))

            calls.append({
                "title": title,
                "url": full_url,
                "deadline": deadline,
                "description": "",
            })

        print(f"   Extracted {len(calls)} calls")
        return calls

    except Exception as e:
        print(f"   Error during Playwright fetch: {e}")
        return []


def find_section_by_heading(main_element, heading_keywords: List[str]):
    """Find a section by H2/H3/H4 heading text."""
    if not main_element:
        return None
    for heading in main_element.find_all(['h2', 'h3', 'h4', 'h5']):
        heading_text = heading.get_text(strip=True).lower()
        for keyword in heading_keywords:
            if keyword.lower() in heading_text:
                return heading
    return None


def extract_section_text(heading_element) -> str:
    """Extract clean text after a heading until next heading."""
    if not heading_element:
        return ""
    parts = []
    current = heading_element.find_next_sibling()
    heading_level = int(heading_element.name[1])
    
    while current:
        if current.name and current.name.startswith('h'):
            try:
                current_level = int(current.name[1])
                if current_level <= heading_level:
                    break
            except:
                pass
        
        if current.name == 'p':
            text = current.get_text(' ', strip=True)
            if text and len(text) > 10:
                parts.append(text)
        elif current.name in ['ul', 'ol']:
            items = current.find_all('li')
            for li in items:
                text = li.get_text(' ', strip=True)
                if text:
                    parts.append(f"• {text}")
        elif current.name == 'div':
            paragraphs = current.find_all('p', recursive=False)
            for p in paragraphs:
                text = p.get_text(' ', strip=True)
                if text and len(text) > 10:
                    parts.append(text)
        
        current = current.find_next_sibling()
        if len(' '.join(parts)) > 2000:
            break
    
    return ' '.join(parts)


def extract_section_chunks(soup, description: str, deadline: Optional[str], 
                          proclamation_budget: Optional[str] = None) -> List[Dict[str, str]]:
    """Extract structured section chunks from HTML for better RAG performance."""
    chunks = []
    main = soup.find('main') or soup.find('article') or soup.find(class_='content')
    
    # 1. BUDGET & FINANSIERING
    budget_parts = []
    
    if proclamation_budget:
        budget_parts.append(f"Utlysta medel: {proclamation_budget}")
    
    if main:
        budget_section = find_section_by_heading(main, ['budget', 'finansiering', 'stöd', 'bidrag', 'medel'])
        if budget_section:
            budget_text = extract_section_text(budget_section)
            if len(budget_text) > 30 and (not proclamation_budget or budget_text[:50].lower() not in proclamation_budget.lower()):
                budget_parts.append(budget_text[:800])
    
    if not budget_parts:
        for sent in description.split('.'):
            if any(kw in sent.lower() for kw in ['utlysta medel', 'budget', 'finansiering', 'miljoner']) and re.search(r'\d+', sent):
                if 30 < len(sent.strip()) < 300:
                    cleaned = re.sub(r'##[^#]+##', '', sent.strip())
                    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
                    if len(cleaned) > 30:
                        budget_parts.append(cleaned + '.')
                        break
    
    if budget_parts:
        chunks.append({"heading": "Budget & Finansiering", "content": '\n'.join(budget_parts)})
    
    # 2. ELIGIBILITY
    eligibility_text = ""
    if main:
        eligibility_section = find_section_by_heading(main, ['vem kan söka', 'sökande', 'behörighet', 'öppen för'])
        if eligibility_section:
            eligibility_text = extract_section_text(eligibility_section)
    
    if not eligibility_text or len(eligibility_text) < 30:
        vem_match = re.search(r'vem\s+kan\s+söka[:\s]*(.*?)(?=\n(?:budget|syfte|ansökan|$))', description, re.IGNORECASE | re.DOTALL)
        if vem_match:
            eligibility_text = re.sub(r'\s+', ' ', vem_match.group(1).strip())
            eligibility_text = re.sub(r'##[^#]+##', '', eligibility_text)
    
    if eligibility_text and len(eligibility_text) > 30:
        chunks.append({"heading": "Behörighet & Vem kan söka", "content": eligibility_text[:800]})
    
    # 3. SYFTE & INRIKTNING
    scope_text = ""
    if main:
        scope_section = find_section_by_heading(main, ['syfte', 'bakgrund', 'om utlysningen', 'inriktning'])
        if scope_section:
            scope_text = extract_section_text(scope_section)
    
    if not scope_text or len(scope_text) < 50:
        for line in description.split('\n'):
            if not line.startswith('#') and len(line) > 100 and 'strukturerad information' not in line.lower():
                scope_text = line
                break
    
    if scope_text and len(scope_text) > 50:
        chunks.append({"heading": "Syfte & Inriktning", "content": scope_text[:1000]})
    
    # 4. VIKTIGA DATUM
    if deadline:
        chunks.append({"heading": "Viktiga datum", "content": f"Sista ansökningsdag: {deadline}"})
    
    # 5. ANSÖKAN & PROCESS
    app_text = ""
    if main:
        app_section = find_section_by_heading(main, ['hur ansöker', 'ansökan', 'ansökningsprocess'])
        if app_section:
            app_text = extract_section_text(app_section)
    
    if not app_text or len(app_text) < 30:
        app_match = re.search(r'(?:hur\s+ansöker|ansökan|ansökningsprocess)[:\s]*(.*?)(?=\n(?:budget|vem kan|syfte|$))', description, re.IGNORECASE | re.DOTALL)
        if app_match:
            app_text = re.sub(r'\s+', ' ', app_match.group(1).strip())
            app_text = re.sub(r'##[^#]+##', '', app_text)
    
    if app_text and len(app_text) > 30:
        chunks.append({"heading": "Ansökan & Process", "content": app_text[:1000]})
    
    return chunks


def fetch_call_details(url: str) -> Dict[str, Any]:
    """Fetch detailed information from call detail page using Playwright."""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, timeout=30000, wait_until='networkidle')
            time.sleep(1)
            html = page.content()
            browser.close()
        
        soup = BeautifulSoup(html, "lxml")
        main = soup.find("main") or soup.find("article") or soup
        for tag in main.select("nav, footer, aside, .related, .share, .breadcrumb"):
            tag.decompose()

        sections = []
        
        # Extract title
        h1 = main.find('h1')
        if h1:
            sections.append(f"# {h1.get_text(strip=True)}\n")
        
        # Extract all content structured by headings
        current_section = []
        
        for elem in main.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'ul', 'ol', 'table', 'dl', 'div']):
            if elem.name in ['h1', 'h2', 'h3', 'h4']:
                if current_section:
                    sections.append('\n'.join(current_section))
                    current_section = []
                heading_text = elem.get_text(strip=True)
                if heading_text and len(heading_text) > 3:
                    sections.append(f"\n## {heading_text}\n")
            
            elif elem.name == 'p':
                text = elem.get_text(' ', strip=True)
                if len(text) > 20:
                    current_section.append(text)
            
            elif elem.name in ['ul', 'ol']:
                list_items = []
                for li in elem.find_all('li', recursive=False):
                    li_text = li.get_text(' ', strip=True)
                    if li_text and len(li_text) > 5:
                        list_items.append(f"• {li_text}")
                if list_items:
                    current_section.extend(list_items)
            
            elif elem.name == 'table':
                rows = elem.find_all('tr')
                if rows:
                    current_section.append("\nTABELL:")
                    for row in rows[:10]:
                        cells = [cell.get_text(strip=True) for cell in row.find_all(['td', 'th'])]
                        if cells:
                            current_section.append(" | ".join(cells))
            
            elif elem.name == 'dl':
                dts = elem.find_all('dt')
                dds = elem.find_all('dd')
                for dt, dd in zip(dts, dds):
                    dt_text = dt.get_text(strip=True)
                    dd_text = dd.get_text(strip=True)
                    if dt_text and dd_text:
                        current_section.append(f"{dt_text}: {dd_text}")
        
        if current_section:
            sections.append('\n'.join(current_section))
        
        # Extract structured information
        full_text = '\n'.join(sections).lower()
        original_text = '\n'.join(sections)
        structured_info = []
        
        # Extract deadline from proclamationInfo structure
        deadline = None
        proc_info = soup.select('.proclamationInfo')
        for info_div in proc_info:
            left = info_div.select_one('.left')
            right = info_div.select_one('.right')
            if left and right:
                left_text = left.get_text().lower()
                right_text = right.get_text(strip=True)
                
                if 'sista dag' in left_text:
                    match = re.search(r'(\d{4}-\d{2}-\d{2})', right_text)
                    if match:
                        deadline = match.group(1)
                        print(f"      Deadline from proclamationInfo: {deadline}")
                
                elif 'utlysta medel' in left_text:
                    budget_text = f"Utlysta medel: {right_text}"
                    sections.insert(1, budget_text)
                    print(f"      Budget extracted: {right_text}")
        
        # Try ISO date patterns
        if not deadline:
            iso_patterns = [
                r"sista\s+dag\s+för\s+ans[oö]kan.{0,100}?(\d{4}-\d{2}-\d{2})",
                r"ans[oö]kan(\d{4}-\d{2}-\d{2})",
                r"deadline.{0,50}?(\d{4}-\d{2}-\d{2})",
            ]
            
            for pattern in iso_patterns:
                m = re.search(pattern, original_text, re.IGNORECASE | re.DOTALL)
                if m:
                    deadline = m.group(1)
                    print(f"      Deadline found: {deadline}")
                    break
        
        # Try Swedish date format
        if not deadline:
            priority_patterns = [
                r"sista\s+dag\s+för\s+ans[oö]kan.{0,100}(\d{1,2}\s+[a-zåäö]+\s+\d{4})",
                r"sista\s+ans[oö]kningsdag.{0,100}(\d{1,2}\s+[a-zåäö]+\s+\d{4})",
                r"ans[oö]k\s+senast.{0,100}(\d{1,2}\s+[a-zåäö]+\s+\d{4})",
                r"stänger.{0,50}(\d{1,2}\s+[a-zåäö]+\s+\d{4})",
            ]
            
            for pattern in priority_patterns:
                m = re.search(pattern, full_text, re.IGNORECASE | re.DOTALL)
                if m:
                    deadline = swedish_date_to_iso(m.group(1))
                    if deadline:
                        print(f"      Deadline found with pattern")
                        break
        
        # Extract budget info
        budget_patterns = [
            r'(?:budget|medel|finansiering).*?(\d+(?:\s*-\s*\d+)?)\s*(?:miljoner?|mkr|kronor)',
            r'(?:maximalt|upp till|högst)\s+(\d+(?:\s*-\s*\d+)?)\s*(?:miljoner?|mkr|kronor)',
            r'(\d+(?:\s*-\s*\d+)?)\s*(?:miljoner?|mkr)\s+kronor',
        ]
        budget_info = []
        for pattern in budget_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            budget_info.extend(matches[:3])
        
        # Extract funding rates
        funding_patterns = [
            r'(?:stödandel|finansieringsgrad)[:\s]+(\d+\s*%)',
            r'(?:maximalt|upp till|högst)\s+(\d+\s*(?:procent|%))',
            r'(\d+\s*%)\s+(?:av|för)',
        ]
        funding_rates = []
        for pattern in funding_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            funding_rates.extend(matches[:2])
        
        # Extract duration
        duration_patterns = [
            r'(?:projekttid|projektperiod)[:\s]+([^\n\.]+)',
            r'(?:pågå|löpa|genomföras).*?(\d+\s*(?:år|månader))',
        ]
        duration_info = []
        for pattern in duration_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            duration_info.extend([str(m) for m in matches[:2]])
        
        # Extract eligibility
        eligibility_patterns = [
            r'(?:vem kan söka|sökande|behörighet)[:\s]+([^\n]+)',
            r'(?:öppen för|riktar sig till)[:\s]+([^\n]+)',
        ]
        eligibility_info = []
        for pattern in eligibility_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            eligibility_info.extend(matches[:2])
        
        # Extract consortium requirements
        consortium_patterns = [
            r'(?:konsortium|samverkan|partner)[:\s]+([^\n]+)',
            r'(?:minst|minimum).*?(\d+)\s+(?:partner|aktörer|parter)',
        ]
        consortium_info = []
        for pattern in consortium_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            consortium_info.extend([str(m) for m in matches[:2]])
        
        # Extract contact info
        contact_patterns = [
            r'(?:kontakt|frågor)[:\s]+([^\n]+)',
            r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})',
        ]
        contact_info = []
        for pattern in contact_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            contact_info.extend(matches[:3])
        
        # Add structured info if found
        if budget_info or funding_rates or duration_info or eligibility_info or consortium_info or contact_info:
            structured_info.append("\n\n=== STRUKTURERAD INFORMATION ===\n")
            
            if budget_info:
                structured_info.append(f"BUDGET: {', '.join(set(budget_info))}")
            if funding_rates:
                structured_info.append(f"STÖDANDEL: {', '.join(set(funding_rates))}")
            if duration_info:
                structured_info.append(f"PROJEKTTID: {', '.join(set(duration_info))}")
            if eligibility_info:
                structured_info.append(f"VEM KAN SÖKA: {'; '.join(set(eligibility_info[:2]))}")
            if consortium_info:
                structured_info.append(f"KONSORTIUM: {'; '.join(set(consortium_info[:2]))}")
            if contact_info:
                structured_info.append(f"KONTAKT: {'; '.join(set(contact_info[:2]))}")
        
        description = '\n'.join(sections)
        if structured_info:
            description += '\n' + '\n'.join(structured_info)
        
        description = re.sub(r'\n{3,}', '\n\n', description)
        description = description.strip()
        
        # Extract section_chunks
        proclamation_budget_text = None
        proc_info = soup.select('.proclamationInfo')
        for info_div in proc_info:
            left = info_div.select_one('.left')
            right = info_div.select_one('.right')
            if left and right and 'utlysta medel' in left.get_text().lower():
                proclamation_budget_text = right.get_text(strip=True)
        
        section_chunks = extract_section_chunks(soup, description, deadline, proclamation_budget_text)
        
        print(f"      Fetched {len(description)} characters")
        if budget_info:
            print(f"      Budget: {budget_info[0]}")
        if funding_rates:
            print(f"      Funding rate: {funding_rates[0]}")
        if section_chunks:
            print(f"      Section chunks: {len(section_chunks)}")
        
        return {
            "description": description[:25000],
            "deadline": deadline,
            "section_chunks": section_chunks,
        }
        
    except Exception as e:
        print(f"   Error fetching details from {url}: {e}")
        return {"description": "", "deadline": None, "section_chunks": []}


def save_call(call: Dict[str, Any]) -> bool:
    """Save call to database with section_chunks."""
    conn = get_connection()
    cur = conn.cursor()
    
    deadline = call.get('deadline')
    if deadline:
        try:
            deadline_date = date.fromisoformat(deadline)
            today = date.today()
            
            if deadline_date < today:
                print(f"      Skipped - deadline passed ({deadline})")
                return False
        except Exception as e:
            print(f"      Warning: Could not parse deadline: {e}")
    
    try:
        cur.execute("""
            INSERT INTO calls (source, title, description, url, deadline, taxonomy_tags, section_chunks)
            VALUES (%s, %s, %s, %s, %s, %s, %s);
        """, (
            'energimyndigheten',
            call['title'],
            call.get('description', ''),
            call['url'],
            call.get('deadline'),
            call.get('taxonomy_tags', []),
            json.dumps(call.get('section_chunks', [])),
        ))
        conn.commit()
        return True
    except Exception as e:
        print(f"      Database error: {e}")
        conn.rollback()
        return False
    finally:
        cur.close()
        conn.close()


def scrape_energimyndigheten():
    """Main scraper function."""
    print("=" * 70)
    print("ENERGIMYNDIGHETEN SCRAPER")
    print("=" * 70)
    print("Extracts: Budget, Eligibility, Scope, Important dates")
    print("Filter: Active and upcoming calls only\n")

    calls = fetch_calls_playwright()
    if not calls:
        print("No calls found")
        return

    print(f"\nFound {len(calls)} potential calls\n")

    saved = 0
    skipped = 0
    with_chunks = 0

    for i, call in enumerate(calls, 1):
        print(f"[{i}/{len(calls)}] {call['title'][:70]}")
        details = fetch_call_details(call["url"])

        if details.get("description"):
            call["description"] = details["description"]
        if details.get("deadline") and not call.get("deadline"):
            call["deadline"] = details["deadline"]
        if details.get("section_chunks"):
            call["section_chunks"] = details["section_chunks"]

        if not is_deadline_valid(call.get("deadline")):
            deadline_str = call.get("deadline", "No deadline")
            print(f"   Skipped (deadline passed: {deadline_str})")
            skipped += 1
            continue

        call["taxonomy_tags"] = guess_tags(call["title"], call.get("description", ""))

        try:
            was_saved = save_call(call)
            if was_saved:
                saved += 1
                
                if call.get('section_chunks'):
                    with_chunks += 1
                
                print(f"   Saved ({saved}/{len(calls)}) | Deadline: {call.get('deadline', 'Not specified')}")
        except Exception as e:
            print(f"   Error during DB insert: {e}")

        time.sleep(0.5)

    print("\n" + "=" * 70)
    print(f"COMPLETE! Saved {saved} calls")
    if saved > 0:
        print(f"With section_chunks: {with_chunks}/{saved} ({with_chunks/saved*100:.1f}%)")
    if skipped:
        print(f"Skipped: {skipped} (closed)")
    print(f"Total found: {len(calls)}")
    print("\nNext step:")
    print("   python -m app.embeddings.generate_embeddings")
    print("=" * 70)


if __name__ == "__main__":
    scrape_energimyndigheten()