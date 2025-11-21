"""
Formas Scraper
- Handles three types of application info:
  1. Accordion structure ("Så här ansöker ni" → click accordions)
  2. Plain text ("Ansökan" heading → extract text)
  3. Mixed content
- Smart stop conditions (button, next heading, or length limit)
- Cookie handling on detail pages
- Extraherar section_chunks (Budget, Eligibility, Focus, Dates, APPLICATION)
"""

import time
import re
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, Page

try:
    from app.db.db import get_connection
except ImportError:
    from db.db import get_connection

BASE_URL = "https://formas.se"
LIST_URL = f"{BASE_URL}/soka-finansiering/alla-utlysningar.html"

SWEDISH_MONTHS = {
    "januari": 1, "februari": 2, "mars": 3, "april": 4,
    "maj": 5, "juni": 6, "juli": 7, "augusti": 8,
    "september": 9, "oktober": 10, "november": 11, "december": 12
}


def swedish_date_to_iso(text: str) -> Optional[str]:
    """Konverterar svenskt datum till ISO-format."""
    if not text:
        return None
    
    t = re.sub(r"\s+", " ", text.strip().lower())
    
    # ISO-format
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        try:
            d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d.strftime("%Y-%m-%d")
        except ValueError:
            pass
    
    # Svenska format
    m = re.search(r"\b(\d{1,2})\s+([a-zåäö]+)\s+(\d{4})\b", t)
    if m:
        day = int(m.group(1))
        month_name = m.group(2)
        year = int(m.group(3))
        month = SWEDISH_MONTHS.get(month_name)
        if month:
            try:
                d = datetime(year, month, day)
                return d.strftime("%Y-%m-%d")
            except ValueError:
                pass
    
    return None


def fetch_call_list_playwright() -> List[Dict[str, str]]:
    """Hämtar lista med URL:er och deadlines från list-sidan."""
    print(f"Hämtar lista av Formas-utlysningar...")
    
    all_calls = []
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            print(f"   Laddar: {LIST_URL}")
            page.goto(LIST_URL, timeout=30000, wait_until='networkidle')
            time.sleep(2)
            
            # Hantera cookie-banner
            print(f"   🍪 Hanterar cookies...")
            try:
                cookie_btn = page.locator('button:has-text("Godkänn alla kakor")').first
                if cookie_btn.is_visible(timeout=3000):
                    cookie_btn.click()
                    print(f"   ✅ Cookies godkända")
                    time.sleep(3)
            except:
                print(f"   ℹ️  Ingen cookie-banner")
            
            # Scrolla till filter-området
            page.evaluate("window.scrollTo(0, 400)")
            time.sleep(1)
            
            # Klicka LABELS, inte buttons. 
            for status in ["Öppen", "Kommande"]:
                try:
                    label = page.locator(f'label:has-text("{status}")').first
                    if label.is_visible(timeout=2000):
                        label.scroll_into_view_if_needed()
                        time.sleep(0.5)
                        label.click()
                        print(f"   ✅ Klickade på: {status}")
                        time.sleep(2)
                except Exception as e:
                    print(f"   ⚠️  Kunde inte klicka {status}: {e}")
            
            time.sleep(3)  # Vänta på att filter appliceras
            
            # Nu ska vi ha bara Öppna + Kommande utlysningar
            html = page.content()
            browser.close()
            
            soup = BeautifulSoup(html, 'lxml')
            
            for link in soup.find_all('a', href=True):
                href = link.get('href', '')
                
                if '/soka-finansiering/alla-utlysningar/utlysningar/' not in href:
                    continue
                
                if any(skip in href for skip in ['/nyheter/', '/kunskap-och-fordjupning/']):
                    continue
                
                url = f"{BASE_URL}{href}" if href.startswith('/') else href
                
                if not any(c['url'] == url for c in all_calls):
                    all_calls.append({'url': url, 'deadline': None})
                    print(f"      • {link.get_text(strip=True)[:50]}...")
            
            print(f"\n   ✅ Hittade {len(all_calls)} utlysningar")
    
    except Exception as e:
        print(f"   ❌ Fel: {e}")
    
    return all_calls


def extract_application_process_with_accordions(page: Page, soup: BeautifulSoup) -> str:
    """
    Extracts application process by:
    1. Finding "Så här ansöker" or "Ansökan" heading
    2. Clicking accordion buttons if they exist
    3. Extracting all content until stop condition
    
    Returns: Combined application process text
    """
    app_content = []
    
    # Find "Så här ansöker" or "Ansökan" heading
    heading_found = False
    try:
        # Try exact matches first
        exact_selectors = [
            'h2:text-is("Så här ansöker ni")',
            'h2:text-is("Så här ansöker du")',
            'h3:text-is("Så här ansöker ni")',
            'h3:text-is("Så här ansöker du")',
            'h2:text-is("Ansökan")',
            'h3:text-is("Ansökan")',
        ]
        
        heading = None
        for selector in exact_selectors:
            try:
                heading = page.locator(selector).first
                if heading.is_visible(timeout=1000):
                    heading_found = True
                    break
            except:
                continue
        
        if heading_found:
            heading.scroll_into_view_if_needed()
            heading_text = heading.text_content()
            print(f"      📋 Found heading: {heading_text}")
            time.sleep(0.5)
        else:
            print(f"      ℹ️  No 'Så här ansöker' or 'Ansökan' heading found")
            return ""
    except:
        print(f"      ℹ️  No application heading found")
        return ""
    
    if not heading_found:
        return ""
    
    # Try to click accordion buttons
    clicked_accordions = 0
    try:
        # Find accordion buttons (.sol-js-toggle-collapse)
        buttons = page.locator('button.sol-js-toggle-collapse').all()
        
        for btn in buttons:
            try:
                text = btn.text_content().strip()
                
                # Stop at "Ansök i Prisma" link/button (not accordion title)
                if 'ansök i prisma' in text.lower() and 'ni ansöker' not in text.lower() and 'du ansöker' not in text.lower():
                    print(f"      🛑 Stopped at blue button: {text[:40]}")
                    break
                
                # Check if it's an application-related accordion
                relevant_keywords = ['ansöker', 'innehålla', 'medelsförvaltare', 'bra att veta', 'registrera', 'hur söker', 'ansökan']
                if any(word in text.lower() for word in relevant_keywords):
                    expanded = btn.get_attribute('aria-expanded')
                    if expanded == 'false':
                        btn.scroll_into_view_if_needed()
                        btn.click()
                        print(f"      ✅ Clicked accordion: {text[:60]}")
                        clicked_accordions += 1
                        time.sleep(0.3)
            except:
                pass
        
        if clicked_accordions > 0:
            print(f"      📦 Expanded {clicked_accordions} accordions")
            time.sleep(1)  # Wait for content to load
    except:
        pass
    
    #extract content from the expanded page
    html = page.content()
    soup = BeautifulSoup(html, 'lxml')
    
    # Find the heading in soup
    h = soup.find(['h2', 'h3'], string=lambda t: t and ('så här ansöker' in t.lower() or t.lower().strip() == 'ansökan'))
    
    if not h:
        print(f"      ⚠️  Could not find heading in soup after expansion")
        return ""
    
    # Strategy 1: Look for .sv-decoration-content divs (accordion content)
    container = h.parent.parent if h.parent else None
    
    if container:
        # Find all next sibling containers
        for sib in container.next_siblings:
            if not hasattr(sib, 'name') or not sib.name:
                continue
            
            # Stop at "Ansök i Prisma" blue button/link
            button_link = sib.find('a', class_='button', string=lambda t: t and 'ansök i prisma' in t.lower())
            if button_link:
                print(f"      🛑 Stopped at 'Ansök i Prisma' button")
                break
            
            # Stop at next major section (Budget, Bedömning, etc.)
            next_heading = sib.find(['h2'], string=lambda t: t and any(word in t.lower() for word in ['budget', 'bedömning', 'vem kan', 'kontakt', 'om utlysningen']))
            if next_heading:
                print(f"      🛑 Stopped at next section: {next_heading.get_text(strip=True)[:40]}")
                break
            
            # Extract accordion content
            content_divs = sib.find_all('div', class_='sv-decoration-content')
            for content_div in content_divs:
                text = content_div.get_text(' ', strip=True)
                if len(text) > 50:
                    app_content.append(text)
            
            # Stop if we've collected enough
            total_length = sum(len(c) for c in app_content)
            if total_length > 2000:
                print(f"      🛑 Stopped at length limit ({total_length} chars)")
                break
    
    # Strategy 2: If no accordion content found, try plain text extraction
    if not app_content:
        print(f"      📝 No accordion content, trying plain text extraction")
        
        # Get text from siblings until next major heading
        for sib in h.parent.next_siblings:
            if not hasattr(sib, 'name') or not sib.name:
                continue
            
            # Stop at "Ansök i Prisma" button
            if 'ansök i prisma' in sib.get_text().lower() and sib.find('a', class_='button'):
                break
            
            # Stop at next heading
            if sib.name in ['h2', 'h3']:
                break
            
            text = sib.get_text(' ', strip=True)
            if len(text) > 50:
                app_content.append(text)
            
            if sum(len(c) for c in app_content) > 1500:
                break
    
    combined = '\n\n'.join(app_content)
    
    if combined:
        print(f"      ✅ Extracted {len(combined)} chars of application info")
    else:
        print(f"      ⚠️  No application content extracted")
    
    return combined


def extract_section_chunks(soup, description: str, budget_amount: Optional[float], deadline: Optional[str], application_text: str = "") -> List[Dict[str, str]]:
    """
    Extracts structured section_chunks from Formas data.
    includes application_text from accordion extraction.
    """
    chunks = []
    desc_lower = description.lower()
    
    # === 1. BUDGET & FINANCING SECTION ===
    budget_parts = []
    
    if budget_amount:
        budget_parts.append(f"Total Budget: {budget_amount:.1f} MSEK")
    
    # FALLBACK: Extract budget from text
    if not budget_parts:
        budget_keywords = ['budgetram', 'totalt', 'miljoner kronor', 'msek', 'mkr', 'euro']
        for sent in description.split('.'):
            if any(kw in sent.lower() for kw in budget_keywords):
                if re.search(r'\d+', sent) and 20 < len(sent.strip()) < 200:
                    cleaned = sent.strip()
                    cleaned = re.sub(r'##[^#]+##', '', cleaned)
                    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
                    if len(cleaned) > 20:
                        budget_parts.append(cleaned + '.')
                        break
    
    # Extract max grant per application
    max_grant_patterns = [
        # EURO patterns
        (r'max(?:imalt)?\s+(\d+(?:\s+\d+)*)\s+euro[^\n]{0,100}(?:per\s+projekt|för.*?svensk|totalt)', 'EUR_K', 1.0),
        (r'upp\s+till\s+(\d+(?:\s+\d+)*)\s+euro', 'EUR_K', 0.99),
        (r'högst\s+(\d+(?:\s+\d+)*)\s+euro', 'EUR_K', 0.98),
        # SEK patterns
        (r'maximalt\s+bidrag[:\s]+(\d+[\d\s,\.]*?)\s*(miljoner?|msek|mkr|kronor)', 'SEK', 0.90),
        (r'högst\s+(\d+[\d\s,\.]*?)\s*(miljoner?|msek|mkr)', 'SEK', 0.89),
        (r'max(?:imalt)?\s+(\d+[\d\s,\.]*?)\s*(miljoner?|msek|mkr)', 'SEK', 0.87),
    ]
    
    for pattern_data in max_grant_patterns:
        if len(pattern_data) == 3:
            pattern, currency_type, priority = pattern_data
        else:
            pattern = pattern_data
            currency_type = 'SEK'
            priority = 0.5
        
        m = re.search(pattern, desc_lower)
        if m:
            amount_str = m.group(1).replace(' ', '').replace(',', '.')
            try:
                amount = float(amount_str)
                
                if currency_type == 'EUR_K':
                    if amount >= 1000:
                        euro_k = amount / 1000
                        budget_parts.append(f"Max per projekt: {euro_k:.0f}K Euro")
                    else:
                        budget_parts.append(f"Max per projekt: {amount:.0f}K Euro")
                    break
                
                elif currency_type == 'SEK':
                    if amount < 100:
                        budget_parts.append(f"Max per projekt: {amount:.1f} MSEK")
                    else:
                        budget_parts.append(f"Max per projekt: {amount/1000000:.1f} MSEK")
                    break
            except:
                pass
    
    if budget_parts:
        chunks.append({
            "heading": "Budget & Finansiering",
            "content": '\n'.join(budget_parts)
        })
    
    # === 2. ELIGIBILITY SECTION ===
    eligibility_parts = []
    
    eligibility_patterns = [
        r'vem kan söka[:\s]*(.{50,800})',
        r'målgrupp[:\s]*(.{50,600})',
        r'behörig(?:a)?[:\s]*(.{50,600})',
        r'(?:ni|du) som söker[:\s]*(.{50,600})',
    ]
    
    for pattern in eligibility_patterns:
        m = re.search(pattern, desc_lower)
        if m:
            elig_text = m.group(1).strip()
            if len(elig_text) > 30:
                cleaned = re.sub(r'\s+', ' ', elig_text)
                eligibility_parts.append(cleaned[:500])
                break
    
    if eligibility_parts:
        chunks.append({
            "heading": "Behörighet & Vem kan söka",
            "content": '\n\n'.join(eligibility_parts)
        })
    
    # === 3. PURPOSE & FOCUS SECTION ===
    purpose_parts = []
    
    purpose_patterns = [
        r'(?:utlysningens\s+)?syfte[:\s]*(.{50,800})',
        r'fokusområden[:\s]*(.{50,600})',
        r'inriktning[:\s]*(.{50,600})',
    ]
    
    for pattern in purpose_patterns:
        m = re.search(pattern, desc_lower)
        if m:
            purpose_text = m.group(1).strip()
            if len(purpose_text) > 30:
                cleaned = re.sub(r'\s+', ' ', purpose_text)
                purpose_parts.append(cleaned[:500])
                break
    
    if purpose_parts:
        chunks.append({
            "heading": "Syfte & Fokusområden",
            "content": '\n\n'.join(purpose_parts)
        })
    
    # === 4. IMPORTANT DATES SECTION ===
    date_parts = []
    
    if deadline:
        date_parts.append(f"Ansök senast: {deadline}")
    
    # Look for opening date
    opens_match = re.search(r'öppnar[:\s]+(\d{4}-\d{2}-\d{2})', desc_lower)
    if opens_match:
        date_parts.append(f"Öppnar: {opens_match.group(1)}")
    
    if date_parts:
        chunks.append({
            "heading": "Viktiga datum",
            "content": '\n'.join(date_parts)
        })
    
    # === 5. APPLICATION PROCESS ===
    if application_text and len(application_text) > 50:
        chunks.append({
            "heading": "Ansökan & Process",
            "content": application_text[:2000]  # Limit to 2000 chars
        })
    
    return chunks


def scrape_detail_page_safe(page, url: str, retry=0) -> Optional[Dict[str, Any]]:
    """
    Scrapear med expansion av ALLT innehåll + accordion-aware application extraction!
    """
    print(f"\n    Scrapear: {url}")
    
    try:
        # Ladda sidan
        page.goto(url, timeout=60000, wait_until='domcontentloaded')
        time.sleep(2)
        
        #Hantera cookie-banner
        print(f"      🍪 Hanterar cookies...")
        try:
            cookie_btn = page.locator('button:has-text("Godkänn alla kakor")').first
            if cookie_btn.is_visible(timeout=3000):
                cookie_btn.click()
                print(f"      ✅ Cookies godkända")
                time.sleep(2)
        except:
            print(f"      ℹ️  Ingen cookie-banner")
        
        # Expandera allt innehåll
        print(f"      🔄 Expanderar innehåll...")
        
        # 1. Klicka alla "Visa mer" / "Läs mer" knappar
        expand_clicked = 0
        try:
            expand_buttons = page.locator('button:has-text("Visa mer"), button:has-text("Läs mer"), button:has-text("Visa fler")').all()
            for btn in expand_buttons:
                try:
                    if btn.is_visible(timeout=1000):
                        btn.scroll_into_view_if_needed()
                        btn.click(timeout=1000)
                        expand_clicked += 1
                        time.sleep(0.3)
                except:
                    pass
            if expand_clicked > 0:
                print(f"         ✅ Klickade {expand_clicked} 'Visa mer' knappar")
        except:
            pass
        
        # Vänta längre på att allt laddats (IMPORTANT!)
        time.sleep(3)
        
        # Get initial soup for extract_call_data
        html = page.content()
        soup = BeautifulSoup(html, 'lxml')
        
        # Extrahera ansökningsinformation med accordion-hantering
        print(f"      🎯 Extraherar ansökningsinformation...")
        application_text = extract_application_process_with_accordions(page, soup)
        
        # Get final HTML after application accordion expansion
        html_final = page.content()
        soup_final = BeautifulSoup(html_final, 'lxml')
        call_data = extract_call_data(soup_final, url, application_text)
        
        if call_data:
            desc_len = len(call_data['description'])
            print(f"      ✅ Extraherade {desc_len} chars")
            
            if desc_len < 1000:
                print(f"      ⚠️  VARNING: Kort beskrivning (<1000 chars)!")
            
            return call_data
        else:
            print(f"      ⚠️  Kunde inte extrahera data")
            return None
    
    except Exception as e:
        if "Timeout" in str(e) and retry < 2:
            print(f"      ⚠️  Timeout - försöker igen (attempt {retry+2}/3)...")
            time.sleep(5)
            return scrape_detail_page_safe(page, url, retry+1)
        else:
            print(f"      ❌ Fel: {e}")
            return None


def extract_call_data(soup, url: str, application_text: str = "") -> Optional[Dict[str, Any]]:
    """Extraherar strukturerad information från Formas-sidan."""
    
    # Titel
    h1 = soup.find('h1')
    title = h1.get_text(strip=True) if h1 else ''
    
    if not title:
        return None
    
    # Bygg rich description (keep for backward compatibility)
    sections = []
    sections.append(f"# {title}\n")
    
    # Main content
    main = soup.find('main') or soup.find('article') or soup.find(class_='content')
    
    if not main:
        return None
    
    # Metadata
    metadata_lines = []
    for p in main.find_all('p', limit=20):
        text = p.get_text(strip=True)
        
        # Deadline
        if re.search(r'sök\s+senast|ansök\s+senast|sista\s+ansökningsdag', text, re.I):
            metadata_lines.append(text)
        
        # Budget
        if re.search(r'budgetram|bidrag|finansiering', text, re.I):
            if any(word in text.lower() for word in ['miljoner', 'msek', 'kronor', 'euro']):
                metadata_lines.append(text)
    
    if metadata_lines:
        sections.append('\n'.join(metadata_lines) + '\n')
    
    # Deadline extraction with IMPROVED patterns
    deadline = None
    
    text_all = soup.get_text(' ', strip=True)
    
    priority_patterns = [
        r'sista\s+ansökningsdatum[:\s]+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}',
        r'sista\s+ansökningsdatum[:\s]+(\d{4}-\d{2}-\d{2})',
        r'sista\s+ansökningsdatum[:\s]+.*?(\d{1,2}\s+[a-zåäö]+\s+\d{4})',
    ]
    
    for pattern in priority_patterns:
        m = re.search(pattern, text_all, re.I)
        if m:
            date_str = m.group(1)
            if re.match(r'\d{4}-\d{2}-\d{2}', date_str):
                deadline = date_str
            else:
                deadline = swedish_date_to_iso(date_str)
            
            if deadline:
                print(f"      📅 Hittade deadline (sista ansökningsdatum): {deadline}")
                break
    
    if not deadline:
        other_patterns = [
            r'sök\s+senast[:\s]+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}',
            r'sök\s+senast[:\s]+(\d{4}-\d{2}-\d{2})',
            r'sök[a]?\s+senast[:\s]+(\d{1,2}\s+[a-zåäö]+\s+\d{4})',
            r'ansök[a]?\s+senast[:\s]+(\d{1,2}\s+[a-zåäö]+\s+\d{4})',
            r'sista\s+ansökningsdag[:\s]+(\d{1,2}\s+[a-zåäö]+\s+\d{4})',
            r'deadline[:\s]+(\d{4}-\d{2}-\d{2})',
        ]
        
        for pattern in other_patterns:
            m = re.search(pattern, text_all, re.I)
            if m:
                date_str = m.group(1)
                if re.match(r'\d{4}-\d{2}-\d{2}', date_str):
                    deadline = date_str
                else:
                    deadline = swedish_date_to_iso(date_str)
                
                if deadline:
                    print(f"      📅 Hittade deadline: {deadline}")
                    break
    
    if not deadline:
        print(f"      ⚠️  Ingen deadline hittad (kan vara kommande)")
    
    # Extrahera allt innehåll från main (for description)
    print(f"      📝 Extraherar allt innehåll...")
    
    all_paragraphs = main.find_all('p')
    print(f"         Hittade {len(all_paragraphs)} paragrafer")
    
    for p in all_paragraphs:
        text = p.get_text(' ', strip=True)
        if text and len(text) > 20:
            sections.append(text)
    
    all_lists = main.find_all(['ul', 'ol'])
    print(f"         Hittade {len(all_lists)} listor")
    
    for ul in all_lists:
        items = ul.find_all('li')
        if items:
            for li in items:
                text = li.get_text(' ', strip=True)
                if text and len(text) > 10:
                    sections.append(f"• {text}")
    
    all_headers = main.find_all(['h2', 'h3', 'h4'])
    print(f"         Hittade {len(all_headers)} headers")
    
    for elem in main.descendants:
        if elem.name in ['h2', 'h3', 'h4']:
            header_text = elem.get_text(strip=True)
            if header_text and len(header_text) > 3:
                if header_text.lower() not in ['innehåll på sidan', 'innehållsförteckning']:
                    sections.append(f"\n## {header_text.upper()}\n")
    
    description = '\n'.join(sections)
    
    # Budget parsing
    budget_amount = None
    budget_text = description.lower()
    
    budget_patterns = [
        (r'budgetram[:\s]+.*?(\d[\d\s]+)\s+kronor', 1.0, 'SEK'),
        (r'bidragsbelopp[:\s]+.*?(\d[\d\s]+)\s+kronor', 0.95, 'SEK'),
        (r'budgetram[:\s]+omkring\s+(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.9, 'SEK_M'),
        (r'budgetram[:\s]+(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.85, 'SEK_M'),
        (r'(\d[\d\s,]+)\s*msek', 0.83, 'SEK_M'),
        (r'omkring\s+(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.7, 'SEK_M'),
        (r'(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.6, 'SEK_M'),
        (r'upp\s+till\s+(\d[\d\s]+)\s+euro', 0.8, 'EUR'),
        (r'maximalt\s+(\d[\d\s]+)\s+euro', 0.8, 'EUR'),
        (r'(\d[\d\s]+)\s+euro', 0.75, 'EUR'),
        (r'(\d[\d\s,]+)\s*miljoner?\s*euro', 0.7, 'EUR_M'),
    ]
    
    best_match = None
    best_priority = 0
    
    for pattern, priority, currency in budget_patterns:
        m = re.search(pattern, budget_text)
        if m and priority > best_priority:
            try:
                amount_str = m.group(1).replace(' ', '').replace(',', '.')
                parsed_amount = float(amount_str)
                
                if 'EUR' in currency:
                    parsed_amount = parsed_amount * 11.5
                
                if '_M' not in currency and parsed_amount >= 100_000:
                    parsed_amount = parsed_amount / 1_000_000
                
                if 0.1 <= parsed_amount <= 10000:
                    best_match = parsed_amount
                    best_priority = priority
            except:
                pass
    
    budget_amount = best_match
    
    #Extract section_chunks with application text.
    section_chunks = extract_section_chunks(soup, description, budget_amount, deadline, application_text)
    
    return {
        'title': title,
        'description': description,
        'url': url,
        'deadline': deadline,
        'budget_amount': budget_amount,
        'section_chunks': section_chunks,
    }


def save_call(call: Dict[str, Any]) -> bool:
    """Sparar till databasen med section_chunks!"""
    from datetime import date
    
    deadline = call.get('deadline')
    
    if deadline:
        try:
            deadline_date = date.fromisoformat(deadline)
            today = date.today()
            
            if deadline_date < today:
                print(f"      ⏭️  SKIPPAR - deadline passerat ({deadline})")
                return False
            else:
                print(f"      📅 Deadline: {deadline}")
        except Exception as e:
            print(f"      ⚠️  Kunde inte parsa deadline: {e}")
    else:
        print(f"      ℹ️  Ingen deadline (kommande utlysning - behåller)")
    
    budget_str = f"{call.get('budget_amount', 0):.1f} MSEK" if call.get('budget_amount') else 'Ej angiven'
    print(f"      💰 Budget: {budget_str}")
    
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("""
            INSERT INTO calls (source, title, description, url, deadline, section_chunks)
            VALUES (%s, %s, %s, %s, %s, %s);
        """, (
            'formas',
            call['title'],
            call['description'],
            call['url'],
            call.get('deadline'),
            json.dumps(call.get('section_chunks', [])),
        ))
        conn.commit()
        return True
    except Exception as e:
        print(f"      ❌ DB-fel: {e}")
        return False
    finally:
        cur.close()
        conn.close()


def scrape_formas():
    """Huvudfunktion för att scrapa Formas, inklusive accordion-aware application extraction."""
    print("="*70)
    print("🌲 FORMAS SCRAPER ")
    print("="*70)
    print("✅ Budget & Finansiering extraction")
    print("✅ Behörighet & Vem kan söka")
    print("✅ Syfte & Fokusområden")
    print("✅ Viktiga datum")
    print("✅ 🆕 APPLICATION PROCESS with accordion clicking!")
    print("   - Handles 'Så här ansöker ni/du' accordions")
    print("   - Handles plain 'Ansökan' text")
    print("   - Smart stop conditions (button, heading, length)")
    print("Strategi: Lista → Expandera → Klicka accordions → Extrahera → Spara\n")
    
    call_list = fetch_call_list_playwright()
    
    if not call_list:
        print("\n❌ Inga utlysningar hittades")
        return
    
    print(f"\n✅ Hittade {len(call_list)} unika utlysningar")
    print("\n" + "="*70)
    print("SCRAPEAR DETALJSIDOR")
    print("="*70)
    
    saved = 0
    failed = 0
    skipped = 0
    with_chunks = 0
    with_app_process = 0
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        
        for i, call_info in enumerate(call_list, 1):
            url = call_info['url']
            
            print(f"\n[{i}/{len(call_list)}]")
            
            call_data = scrape_detail_page_safe(page, url)
            
            if call_data:
                # Show chunk count
                if call_data.get('section_chunks'):
                    chunk_count = len(call_data['section_chunks'])
                    print(f"      📦 Section chunks: {chunk_count}")
                    
                    # Check if has application process
                    for chunk in call_data['section_chunks']:
                        if chunk.get('heading') == 'Ansökan & Process':
                            print(f"      ✅ Application process: {len(chunk.get('content', ''))} chars")
                            break
                
                try:
                    was_saved = save_call(call_data)
                    
                    if was_saved:
                        saved += 1
                        
                        if call_data.get('section_chunks'):
                            with_chunks += 1
                            
                            # Count application process
                            for chunk in call_data['section_chunks']:
                                if chunk.get('heading') == 'Ansökan & Process':
                                    with_app_process += 1
                                    break
                        
                        print(f"      ✅ Sparad ({saved}/{len(call_list)})")
                    else:
                        skipped += 1
                except Exception as e:
                    print(f"      ❌ Kunde inte spara: {e}")
                    failed += 1
            else:
                failed += 1
            
            time.sleep(3)
        
        browser.close()
    
    print("\n" + "="*70)
    print(f"✅ KLART!")
    print(f"📊 Sparade: {saved}/{len(call_list)} utlysningar")
    if saved > 0:
        print(f"🚀 Med section_chunks: {with_chunks}/{saved} ({with_chunks/saved*100:.1f}%)")
        print(f"📄 Med application process: {with_app_process}/{saved} ({with_app_process/saved*100:.1f}%)")
    if skipped > 0:
        print(f"⏭️  Skippade: {skipped} (passerad deadline)")
    if failed > 0:
        print(f"⚠️  Misslyckades: {failed}")
    print("\n📜 Nästa steg:")
    print("   python -m app.embeddings.generate_embeddings")
    print("="*70)


if __name__ == "__main__":
    scrape_formas()