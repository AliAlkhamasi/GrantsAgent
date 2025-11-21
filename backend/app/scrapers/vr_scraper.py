"""
VR (Vetenskapsrådet) Scraper 
- Expanderar allt innehåll
- Extraherar section_chunks (Budget, Eligibility, Scope, Dates)
- Hämtar lista av utlysningar
- Klickar in på varje utlysning
- Expanderar "Visa mer"-knappar och klickbara H2
- Extraherar allt innehåll strukturerat
"""

import time
import re
import json
from datetime import datetime, date
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

try:
    from app.db.db import get_connection
except ImportError:
    from db.db import get_connection

BASE_URL = "https://www.vr.se"
LIST_URL = f"{BASE_URL}/soka-finansiering/utlysningar-och-beslut.html?filters=callsOpen;callsUpcoming;&selectedSubject=all"

# Svenska månader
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
    
    # Format: "27 augusti 2025 – 28 oktober 2025" (ta sista datumet)
    dates = re.findall(r"(\d{1,2}\s+[a-zåäö]+\s+\d{4})", t)
    if dates:
        # Ta sista datumet (deadline)
        last_date = dates[-1]
        m = re.match(r"(\d{1,2})\s+([a-zåäö]+)\s+(\d{4})", last_date)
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
    
    # Format: "15 mars 2025"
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
    print(f"Hämtar lista av VR-utlysningar...")
    
    all_calls = []
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            print(f"   Laddar: {LIST_URL[:80]}...")
            page.goto(LIST_URL, timeout=30000, wait_until='networkidle')
            time.sleep(2)
            
            # Klicka på "Visa fler"-knappar
            clicked = page.evaluate('''() => {
                const buttons = document.querySelectorAll('button.content__loadmore');
                let count = 0;
                buttons.forEach(button => {
                    if (button.offsetParent !== null) {
                        button.click();
                        count++;
                    }
                });
                return count;
            }''')
            
            if clicked > 0:
                print(f"   🖱️  Klickade på {clicked} 'Visa fler'-knappar")
                time.sleep(3)
            
            # Hämta HTML och parsa med BeautifulSoup
            html = page.content()
            browser.close()
            
            soup = BeautifulSoup(html, 'lxml')
            articles = soup.find_all('article', class_='content__list__item')
            
            for article in articles:
                # URL
                link = article.find('a', href=True)
                if not link:
                    continue
                
                href = link.get('href', '')
                url = f"{BASE_URL}{href}" if href.startswith('/') else href
                
                # Deadline från list-sidan
                date_elem = article.find('p', class_='content__list__text__date')
                deadline = None
                if date_elem:
                    date_text = date_elem.get_text(strip=True)
                    deadline = swedish_date_to_iso(date_text)
                
                all_calls.append({
                    'url': url,
                    'deadline': deadline,
                })
            
            print(f"   ✅ Hittade {len(all_calls)} utlysningar")
    
    except Exception as e:
        print(f"   ❌ Fel: {e}")
    
    return all_calls

def extract_section_chunks(soup, description: str, budget_amount: Optional[float], deadline: Optional[str]) -> List[Dict[str, str]]:
    """
    Extracts structured section_chunks from VR data.
    Each chunk has: {"heading": str, "content": str}
    """
    chunks = []
    desc_lower = description.lower()
    
    # === 1. BUDGET & FINANSIERING SECTION ===
    budget_parts = []
    
    if budget_amount:
        budget_parts.append(f"Total Budget: {budget_amount:.1f} MSEK")
    
    # Extract budget details from description
    bidrag_pattern = r'bidragsbelopp[:\s]+.*?(\d[\d\s]+)\s+(kronor|kr)'
    m = re.search(bidrag_pattern, desc_lower)
    if m:
        try:
            amount_str = m.group(1).replace(' ', '')
            amount = float(amount_str) / 1_000_000
            budget_parts.append(f"Bidragsbelopp: {amount:.1f} MSEK")
        except:
            pass
    
    # Look for grant period/duration
    if 'bidragstid' in desc_lower:
        tid_pattern = r'bidragstid[:\s]+([^\n]+)'
        m = re.search(tid_pattern, desc_lower)
        if m:
            tid_text = m.group(1).strip()
            if len(tid_text) < 100:
                budget_parts.append(f"Bidragstid: {tid_text}")
    
    # Look for grant type (bidragsform)
    if 'bidragsform' in desc_lower:
        form_pattern = r'bidragsform[:\s]+([^\n]+)'
        m = re.search(form_pattern, desc_lower)
        if m:
            form_text = m.group(1).strip()
            if len(form_text) < 100:
                budget_parts.append(f"Bidragsform: {form_text}")
    
    if budget_parts:
        chunks.append({
            "heading": "Budget & Finansiering",
            "content": '\n'.join(budget_parts)
        })
    
    # === 2. ELIGIBILITY & VEM KAN SÖKA ===
    eligibility_parts = []
    
    # Look for "Vem kan söka" or "Söks av" section
    vem_patterns = [
        r'vem\s+kan\s+söka[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|bidragsform|bidragstid|$)',
        r'söks\s+av[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|bidragsform|bidragstid|$)',
        r'målgrupp[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)',
    ]
    
    for pattern in vem_patterns:
        m = re.search(pattern, description, re.IGNORECASE | re.DOTALL)
        if m:
            vem_text = m.group(1).strip()
            if len(vem_text) > 20:
                # Clean up
                vem_text = re.sub(r'\s+', ' ', vem_text)
                # Take first paragraph or up to 500 chars
                first_para = vem_text.split('\n\n')[0] if '\n\n' in vem_text else vem_text
                eligibility_parts.append(first_para[:500])
                break
    
    # Look in ÖVERSIKT section for "Söks av"
    if not eligibility_parts and 'översikt' in desc_lower:
        oversikt_start = desc_lower.find('översikt')
        oversikt_section = description[oversikt_start:oversikt_start+2000]
        
        if 'söks av' in oversikt_section.lower():
            soks_pos = oversikt_section.lower().find('söks av')
            context = oversikt_section[soks_pos:soks_pos+300]
            context = re.sub(r'\s+', ' ', context).strip()
            if len(context) > 30:
                eligibility_parts.append(context)
    
    # Fallback: Look for common eligibility keywords
    if not eligibility_parts:
        keywords = ['forskare', 'universitet', 'högskola', 'forskningsinstitut', 'lärosäte']
        for kw in keywords:
            if kw in desc_lower:
                # Find sentence containing keyword
                sentences = description.split('.')
                for sent in sentences:
                    if kw in sent.lower() and len(sent) > 30 and 'söka' in sent.lower():
                        eligibility_parts.append(sent.strip() + '.')
                        break
                if eligibility_parts:
                    break
    
    if eligibility_parts:
        chunks.append({
            "heading": "Behörighet & Vem kan söka",
            "content": ' '.join(eligibility_parts)
        })
    
    # === 3. SYFTE & FOKUSOMRÅDEN (SCOPE) ===
    scope_parts = []
    
    # Look for purpose/scope sections
    scope_patterns = [
        r'(bakgrund och )?syfte[:\s]*(.*?)(?=\n##|\nvem\s+kan|bidragsform|$)',
        r'om\s+utlysningen[:\s]*(.*?)(?=\n##|\nvem\s+kan|$)',
        r'beskrivning[:\s]*(.*?)(?=\n##|\nvem\s+kan|$)',
    ]
    
    for pattern in scope_patterns:
        m = re.search(pattern, description, re.IGNORECASE | re.DOTALL)
        if m:
            scope_text = m.group(2) if len(m.groups()) > 1 else m.group(1)
            scope_text = scope_text.strip()
            if len(scope_text) > 50:
                # Take first paragraph or up to 1000 chars
                scope_text = re.sub(r'\s+', ' ', scope_text)
                first_para = scope_text.split('\n\n')[0] if '\n\n' in scope_text else scope_text
                scope_parts.append(first_para[:1000])
                break
    
    # If no explicit scope, try to extract first meaningful paragraph after title
    if not scope_parts:
        lines = description.split('\n')
        for i, line in enumerate(lines):
            # Skip title, deadline, headers, short lines
            if line.startswith('#') or 'deadline' in line.lower() or len(line) < 50:
                continue
            # Skip metadata lines
            if any(kw in line.lower() for kw in ['bidragsform', 'bidragstid', 'söks av']):
                continue
            # Found first substantial paragraph
            if len(line) > 100:
                scope_parts.append(line[:1000])
                break
    
    if scope_parts:
        chunks.append({
            "heading": "Syfte & Fokusområden",
            "content": '\n'.join(scope_parts)
        })
    
    # === 4. VIKTIGA DATUM  ===
    date_parts = []
    
    if deadline:
        date_parts.append(f"Sista ansökningsdag: {deadline}")
    
    # Look for other important dates
    timeline_patterns = [
        (r'öppnar[:\s]*(\d{1,2}\s+\w+(?:,?\s*\d{4})?)', 'Öppnar'),
        (r'beviljas[:\s]*(\d{1,2}\s+\w+(?:,?\s*\d{4})?)', 'Beviljas'),
        (r'projektstart[:\s]*(\d{1,2}\s+\w+(?:,?\s*\d{4})?)', 'Projektstart'),
    ]
    
    for pattern, label in timeline_patterns:
        m = re.search(pattern, desc_lower)
        if m:
            date_text = m.group(1).strip()
            date_iso = swedish_date_to_iso(date_text)
            if date_iso:
                date_parts.append(f"{label}: {date_text}")
    
    if date_parts:
        chunks.append({
            "heading": "Viktiga datum",
            "content": '\n'.join(date_parts)
        })
    
    # === 5. ANSÖKAN & PROCESS ===
    app_sections = []
    
    # Find these headings in the HTML (flexible matching)
    app_heading_keywords = [
        ('ansökningsförfarande', 'Ansökningsförfarande'),
        ('krav för att ansöka', 'Krav för att ansöka'),
        ('vad ska ansökan innehålla', 'Vad ska ansökan innehålla'),
        ('så bedöms', 'Så bedöms ansökan'),  # Matches both "din ansökan" and just "ansökan"
    ]
    
    main = soup.find('main') or soup.find('article') or soup
    if main:
        for keyword, display_name in app_heading_keywords:
            # Find H2 heading containing this keyword (flexible matching)
            for h2 in main.find_all('h2'):
                heading_text = h2.get_text(strip=True).lower()
                if keyword in heading_text:
                    # Extract all content after this H2 until next H2
                    section_content = []
                    current = h2.find_next_sibling()
                    
                    while current:
                        # Stop at next H2 (same level heading)
                        if current.name == 'h2':
                            break
                        
                        # Extract paragraphs
                        if current.name == 'p':
                            text = current.get_text(' ', strip=True)
                            if text and len(text) > 10:
                                section_content.append(text)
                        
                        # Extract lists (including subsections)
                        elif current.name in ['ul', 'ol']:
                            for li in current.find_all('li'):
                                li_text = li.get_text(' ', strip=True)
                                if li_text and len(li_text) > 5:
                                    section_content.append(f"• {li_text}")
                        
                        # Extract H3 subsections
                        elif current.name == 'h3':
                            h3_text = current.get_text(strip=True)
                            if h3_text:
                                section_content.append(f"\n{h3_text}:")
                        
                        # Extract divs that might contain content
                        elif current.name == 'div':
                            for p in current.find_all('p', recursive=False):
                                p_text = p.get_text(' ', strip=True)
                                if p_text and len(p_text) > 10:
                                    section_content.append(p_text)
                        
                        current = current.find_next_sibling()
                        
                        # Safety: stop if we've collected a lot
                        if len(' '.join(section_content)) > 3000:
                            break
                    
                    if section_content:
                        # Add section with heading
                        section_text = '\n'.join(section_content)
                        app_sections.append(f"## {h2.get_text(strip=True)}\n{section_text}")
                    
                    break  # Found this keyword, move to next
    
    # If we found any application sections, combine them
    if app_sections:
        combined_app = '\n\n'.join(app_sections)
        chunks.append({
            "heading": "Ansökan & Process",
            "content": combined_app[:2500]  # Limit to 2500 chars total
        })
    
    return chunks


def scrape_detail_page(url: str) -> Optional[Dict[str, Any]]:
    """Scrapear en enskild VR-utlysning med ALLT innehåll."""
    print(f"\n   🔍 Scrapear: {url}")
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            # Ladda sidan
            page.goto(url, timeout=30000)
            page.wait_for_load_state('networkidle')
            time.sleep(1)
            
            # Expandera "Visa mer"-knappar
            buttons = page.locator('button:has-text("Visa mer")')
            button_count = buttons.count()
            
            if button_count > 0:
                print(f"      🖱️  Expanderar {button_count} 'Visa mer'-knappar...")
                for i in range(button_count):
                    try:
                        buttons.nth(i).click(timeout=5000)
                        time.sleep(0.3)
                    except:
                        pass
                
                time.sleep(2)
            
            # Expandera klickbara H2/H3-headers
            print(f"      🖱️  Expanderar klickbara headers...")
            headers = page.locator('h2, h3')
            header_count = headers.count()
            
            clicked_headers = 0
            for i in range(header_count):
                try:
                    header = headers.nth(i)
                    header_text = header.inner_text()
                    
                    # Försök klicka
                    header.click(timeout=2000)
                    clicked_headers += 1
                    time.sleep(0.5)
                    
                    # Extra väntetid för vissa headers
                    if any(kw in header_text.lower() for kw in ['snabbfakta', 'fakta', 'översikt']):
                        time.sleep(1)
                except:
                    pass
            
            if clicked_headers > 0:
                print(f"         Klickade på {clicked_headers} headers")
            
            time.sleep(3)
            
            # Hämta HTML
            html = page.content()
            browser.close()
            
            # Parsa
            soup = BeautifulSoup(html, 'lxml')
            call_data = extract_call_data(soup, url)
            
            if call_data:
                print(f"      ✅ Extraherade {len(call_data['description'])} chars")
                return call_data
            else:
                print(f"      ⚠️ Kunde inte extrahera data")
                return None
    
    except Exception as e:
        print(f"      ❌ Fel: {e}")
        return None


def extract_call_data(soup, url: str) -> Optional[Dict[str, Any]]:
    """Extraherar strukturerad information från VR-sidan."""
    
    # === 1. TITEL ===
    h1 = soup.find('h1')
    title = h1.get_text(strip=True) if h1 else ''
    
    if not title:
        return None
    
    # === 1.5. DETEKTERA EXTERNA LÄNKAR ===
    main = soup.find('main') or soup.find('article') or soup.find(class_='content')
    
    if main:
        main_text = main.get_text().lower()
        
        # Om sidan är typ "utlysningstexten finns på engelska här finns utlysningstexten"
        is_external_link = (
            'utlysningstexten' in main_text and 
            'här finns' in main_text and
            len(main_text) < 500  # Väldigt lite innehåll
        )
        
        if is_external_link:
            print(f"      ⚠️ Extern länk - hoppar över (VR hänvisar till annan sida)")
            return None
    
    if not main:
        return None
    
    # === 2. BYGG RICH DESCRIPTION ===
    sections = []
    
    sections.append(f"# {title}\n")
    
    # === 3. EXTRAHERA METADATA FRÅN ÖVERSIKT ===
    metadata_lines = []
    
    # Metod 1: Leta efter dl/dt/dd struktur
    metadata_lists = main.find_all('dl')
    for dl in metadata_lists:
        terms = dl.find_all('dt')
        descriptions = dl.find_all('dd')
        
        for term, desc in zip(terms, descriptions):
            term_text = term.get_text(strip=True)
            desc_text = desc.get_text(strip=True)
            if term_text and desc_text:
                metadata_lines.append(f"{term_text}: {desc_text}")
    
    # Metod 2: Leta efter specifika metadata-ord
    if not metadata_lines:
        for elem in main.find_all(['p', 'div']):
            text = elem.get_text(strip=True)
            if text and any(kw in text.lower() for kw in [
                'bidragsform', 'bidragstid', 'bidragsbelopp', 'budgetram', 'söks av'
            ]):
                metadata_lines.append(text)
    
    # Lägg till metadata i början
    if metadata_lines:
        sections.append("\n## ÖVERSIKT\n")
        sections.append('\n\n'.join(metadata_lines))
    
    # === 4. DEADLINE ===
    deadline = None
    deadline_text = None
    
    # Leta efter deadline i olika format
    soup_text = soup.get_text()
    
    # Metod 1: Leta efter "sista ansökningsdag" eller liknande
    deadline_patterns = [
        r'sista\s+ans[oö]kningsdag[:\s]+([^\n]+)',
        r'ans[oö]k\s+senast[:\s]+([^\n]+)',
        r'deadline[:\s]+([^\n]+)',
    ]
    
    for pattern in deadline_patterns:
        m = re.search(pattern, soup_text, re.IGNORECASE)
        if m:
            deadline_text = m.group(1).strip()
            deadline = swedish_date_to_iso(deadline_text)
            if deadline:
                break
    
    # Metod 2: Leta i datum-element
    if not deadline:
        date_elem = soup.find('p', class_=lambda x: x and 'date' in x.lower())
        if date_elem:
            date_text = date_elem.get_text(strip=True)
            deadline = swedish_date_to_iso(date_text)
            if deadline:
                deadline_text = date_text
    
    if deadline_text:
        sections.append(f"**Deadline:** {deadline_text}\n")
    
    # === 5. EXTRAHERA ALLA SEKTIONER ===
    headers = main.find_all(['h2', 'h3'])
    
    # Skippa innehållsförteckning
    skip_headers = ['innehåll på sidan', 'innehållsförteckning', 'table of contents']
    
    for header in headers:
        header_text = header.get_text(strip=True)
        
        if not header_text or len(header_text) < 3:
            continue
        
        if header_text.lower() in skip_headers:
            continue
        
        # Hitta innehåll efter header
        content_parts = []
        current = header.find_next_sibling()
        
        while current and current.name not in ['h2', 'h3']:
            if current.name == 'p':
                text = current.get_text(strip=True)
                if text and len(text) > 10:
                    content_parts.append(text)
            elif current.name == 'ul':
                items = current.find_all('li')
                for item in items:
                    text = item.get_text(strip=True)
                    if text and len(text) > 10:
                        content_parts.append(f"• {text}")
            elif current.name == 'div':
                paras = current.find_all('p')
                for p in paras:
                    text = p.get_text(strip=True)
                    if text and len(text) > 10:
                        content_parts.append(text)
            
            current = current.find_next_sibling()
        
        # Lägg till sektion
        if content_parts:
            sections.append(f"\n## {header_text.upper()}\n")
            sections.append('\n\n'.join(content_parts))
    
    # === 6. OM INGA HEADERS, TA ALLA PARAGRAFER ===
    if len(sections) < 3:
        paragraphs = main.find_all('p')
        if paragraphs:
            sections.append("\n## BESKRIVNING\n")
            for p in paragraphs:
                text = p.get_text(strip=True)
                if text and len(text) > 20:
                    sections.append(text)
    
    description = '\n'.join(sections)
    
    # === 7. EXTRAHERA BUDGET ===
    budget_amount = None
    budget_text = description.lower()
    
    budget_patterns = [
        # VR-specifika patterns (med eller utan mellanslag i siffror)
        (r'bidragsbelopp[:\s]+.*?(\d[\d\s]+)\s+kronor', 1.0),  # "Bidragsbelopp: 4 500 000 kronor"
        (r'max\s+totalt\s+(\d[\d\s]+)\s+kronor', 0.95),  # "Max totalt 4 500 000 kronor"
        (r'budgetram[:\s]+omkring\s+(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.9),
        (r'budgetram[:\s]+(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.85),
        # Generella patterns
        (r'omkring\s+(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.7),
        (r'(\d[\d\s,]+)\s*miljoner?\s*kronor', 0.6),
        (r'(\d[\d\s,]+)\s*mkr', 0.5),
    ]
    
    best_match = None
    best_priority = 0
    
    for pattern, priority in budget_patterns:
        m = re.search(pattern, budget_text)
        if m and priority > best_priority:
            try:
                amount_str = m.group(1)
                
                # Ta bort mellanslag och ersätt komma med punkt
                amount_str = amount_str.replace(' ', '').replace(',', '.')
                
                parsed_amount = float(amount_str)
                
                # Om det är i kronor (stora tal), konvertera till miljoner
                if parsed_amount >= 100_000:
                    parsed_amount = parsed_amount / 1_000_000
                
                # Validera
                if 0.1 <= parsed_amount <= 10000:
                    best_match = parsed_amount
                    best_priority = priority
            except:
                pass
    
    budget_amount = best_match
    
    #Extract section_chunks
    section_chunks = extract_section_chunks(soup, description, budget_amount, deadline)
    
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
    deadline = call.get('deadline')
    
    # Check if deadline has passed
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
        # No deadline found, might be "kommande" (upcoming)
        print(f"      ℹ️  Ingen deadline (kommande utlysning - behåller)")
    
    # Budget info (for logging)
    budget_str = f"{call.get('budget_amount', 0):.1f} MSEK" if call.get('budget_amount') else 'Ej angiven'
    print(f"      💰 Budget: {budget_str}")
    
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("""
            INSERT INTO calls (source, title, description, url, deadline, section_chunks)
            VALUES (%s, %s, %s, %s, %s, %s);
        """, (
            'vr',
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
        conn.rollback()
        return False
    finally:
        cur.close()
        conn.close()


def scrape_vr():
    """Huvudfunktion för att scrapa VR"""
    print("="*70)
    print("🔬 VR (VETENSKAPSRÅDET) SCRAPER")
    print("="*70)
    print("✅ Budget & Finansiering extraction")
    print("✅ Behörighet & Vem kan söka")
    print("✅ Syfte & Fokusområden")
    print("✅ Viktiga datum")
    print("Strategi: Hämta lista + deadlines → Scrapa detaljsida → section_chunks\n")
    
    # STEG 1: Hämta lista med URLs och deadlines
    call_list = fetch_call_list_playwright()
    
    if not call_list:
        print("\n❌ Inga utlysningar hittades")
        return
    
    print(f"\n✅ Hittade {len(call_list)} unika utlysningar")
    print("\n" + "="*70)
    print("SCRAPEAR DETALJSIDOR")
    print("="*70)
    
    # STEG 2: Scrapa varje detaljsida
    saved = 0
    failed = 0
    skipped = 0
    with_chunks = 0
    
    for i, call_info in enumerate(call_list, 1):
        url = call_info['url']
        deadline_from_list = call_info['deadline']
        
        print(f"\n[{i}/{len(call_list)}]")
        
        call_data = scrape_detail_page(url)
        
        if call_data:
            # Använd deadline från list-sidan om detaljsidan inte har någon
            if not call_data.get('deadline') and deadline_from_list:
                call_data['deadline'] = deadline_from_list
            
            # Show chunk count (but don't increment counter yet)
            if call_data.get('section_chunks'):
                chunk_count = len(call_data['section_chunks'])
                print(f"      📦 Section chunks: {chunk_count}")
            
            try:
                was_saved = save_call(call_data)
                
                if was_saved:
                    saved += 1
                    
                    if call_data.get('section_chunks'):
                        with_chunks += 1
                    
                    print(f"      ✅ Sparad ({saved}/{len(call_list)})")
                else:
                    skipped += 1
            except Exception as e:
                print(f"      ❌ Kunde inte spara: {e}")
                failed += 1
        else:
            failed += 1
        
        time.sleep(2)
    
    print("\n" + "="*70)
    print(f"✅ KLART!")
    print(f"📊 Sparade: {saved}/{len(call_list)} utlysningar")
    if saved > 0:
        print(f"🚀 Med section_chunks: {with_chunks}/{saved} ({with_chunks/saved*100:.1f}%)")
    if skipped > 0:
        print(f"⏭️  Skippade: {skipped} (passerad deadline)")
    if failed > 0:
        print(f"⚠️ Misslyckades: {failed}")
    print("\n📜 Nästa steg:")
    print("   python -m app.embeddings.generate_embeddings")
    print("="*70)


if __name__ == "__main__":
    scrape_vr()