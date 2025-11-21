"""
Forte Scraper
- Expanderar ALLt innehåll
- Extraherar section_chunks (Budget, Eligibility, Scope, Dates)
- Hämtar lista av utlysningar
- Klickar in på varje utlysning
- Expanderar "Visa mer"-knappar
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

BASE_URL = "https://forte.se"
UTLYSNINGAR_URLS = [
    f"{BASE_URL}/sok-finansiering/utlysningar/?status=Öppen",
    f"{BASE_URL}/sok-finansiering/utlysningar/?status=Kommande",
]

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
    
    # ISO-format
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        try:
            d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d.strftime("%Y-%m-%d")
        except ValueError:
            pass
    
    # Svenska format: "15 mars 2025" eller "2 december"
    m = re.search(r"\b(\d{1,2})\s+([a-zåäö]+)(?:\s+(\d{4}))?\b", t)
    if m:
        day = int(m.group(1))
        month_name = m.group(2)
        year = int(m.group(3)) if m.group(3) else datetime.now().year
        month = SWEDISH_MONTHS.get(month_name)
        if month:
            try:
                d = datetime(year, month, day)
                return d.strftime("%Y-%m-%d")
            except ValueError:
                pass
    
    return None


def fetch_call_list_playwright() -> List[str]:
    """Hämtar lista med URL:er till utlysningar."""
    print(f"Hämtar lista av Forte-utlysningar...")
    
    all_urls = []
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            for list_url in UTLYSNINGAR_URLS:
                status = list_url.split('status=')[-1]
                print(f"\n   📄 Status: {status}")
                
                page.goto(list_url, timeout=30000, wait_until='networkidle')
                time.sleep(2)
                
                # Hitta alla länkar till utlysningar
                links = page.locator('article a[href*="/utlysningar/"]')
                count = links.count()
                
                for i in range(count):
                    href = links.nth(i).get_attribute('href')
                    if href and '/utlysningar/' in href:
                        full_url = f"{BASE_URL}{href}" if href.startswith('/') else href
                        if full_url not in all_urls:
                            all_urls.append(full_url)
                
                print(f"      ✅ Hittade {count} utlysningar")
            
            browser.close()
    
    except Exception as e:
        print(f"   ❌ Fel: {e}")
    
    return all_urls


def extract_section_chunks(soup, description: str, budget_amount: Optional[float], deadline: Optional[str]) -> List[Dict[str, str]]:
    """
    Extracts structured section_chunks from Forte data.
    Each chunk has: {"heading": str, "content": str}
    """
    chunks = []
    desc_lower = description.lower()
    
    # === 1. BUDGET & FINANSIERING SECTION (ENHANCED!) ===
    budget_parts = []
    
    # Primary: Use parsed budget_amount if available
    if budget_amount:
        budget_parts.append(f"Total Budget: {budget_amount:.1f} MSEK")
    
    # FALLBACK: Extract budget from text even if parsing failed
    if not budget_parts:
        budget_keywords = ['budget', 'finansier', 'medel', 'totalt', 'miljoner kronor', 'msek', 'mkr', 'euro']
        for sent in description.split('.'):
            if any(kw in sent.lower() for kw in budget_keywords):
                if re.search(r'\d+', sent) and 20 < len(sent.strip()) < 200:
                    # Clean headers
                    cleaned = sent.strip()
                    cleaned = re.sub(r'##[^#]+##', '', cleaned)
                    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
                    if len(cleaned) > 20:
                        budget_parts.append(cleaned + '.')
                        break
    
    # Extract max grant per application (ENHANCED patterns + EURO!)
    max_grant_patterns = [
        # EURO PATTERNS (HIGH PRIORITY)
        (r'max(?:imalt)?\s+(\d+(?:\s+\d+)*)\s+euro[^\n]{0,100}(?:per\s+projekt|för.*?svensk|totalt)', 'EUR_K', 1.0),
        (r'upp\s+till\s+(\d+(?:\s+\d+)*)\s+euro', 'EUR_K', 0.99),
        (r'högst\s+(\d+(?:\s+\d+)*)\s+euro', 'EUR_K', 0.98),
        (r'(\d+(?:\s+\d+)*)\s+euro[^\n]{0,100}(?:per\s+projekt|för.*?svensk)', 'EUR_K', 0.97),
        
        # SEK PATTERNS (MEDIUM PRIORITY)
        (r'bidragsbelopp[:\s]+(\d+[\d\s,\.]*?)\s*(kr|kronor|msek|miljoner)', 'SEK', 0.95),
        (r'maximalt\s+bidrag[:\s]+(\d+[\d\s,\.]*?)\s*(kr|kronor|msek|miljoner)', 'SEK', 0.94),
        (r'högst\s+(\d+[\d\s,\.]*?)\s*(msek|miljoner\s*kronor)', 'SEK', 0.93),
        (r'upp\s+till\s+(\d+[\d\s,\.]*?)\s*(msek|mkr)', 'SEK', 0.92),
        (r'max(?:imalt)?\s+(\d+[\d\s,\.]*?)\s*(msek|mkr|miljoner)', 'SEK', 0.91),
        (r'per\s+(?:projekt|ansökan)[^\d]{0,20}?(\d+[\d\s,\.]*?)\s*(miljoner?|msek)', 'SEK', 0.90),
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
                
                # Handle Euro amounts
                if currency_type == 'EUR_K':
                    if amount >= 1000:
                        euro_k = amount / 1000
                        budget_parts.append(f"Max per projekt: {euro_k:.0f}K Euro")
                    else:
                        budget_parts.append(f"Max per projekt: {amount:.0f}K Euro")
                    break
                
                # Handle SEK
                elif currency_type == 'SEK':
                    unit = m.group(2) if m.lastindex >= 2 else ''
                    if 'msek' in unit or 'miljoner' in unit or 'mkr' in unit:
                        budget_parts.append(f"Max per application: {amount:.1f} MSEK")
                    else:
                        budget_parts.append(f"Max per application: {amount/1_000_000:.1f} MSEK")
                    break
            except:
                pass
    
    # Extract funding rate (MORE patterns)
    funding_patterns = [
        r'stödandel[:\s]+(\d+\s*%)',
        r'finansieringsgrad[:\s]+(\d+\s*%)',
        r'upp\s+till\s+(\d+\s*%)',
        r'maximalt\s+(\d+\s*%)',
        r'(\d+\s*%)\s*(?:av|för)',
    ]
    
    for pattern in funding_patterns:
        m = re.search(pattern, desc_lower)
        if m:
            budget_parts.append(f"Stödandel: {m.group(1)}")
            break
    
    # Extract project duration (MORE patterns)
    duration_patterns = [
        r'projekttid[:\s]+([^\n\.]{10,80})',
        r'projektperiod[:\s]+([^\n\.]{10,80})',
        r'pågå.*?(\d+\s*(?:år|månader|month))',
        r'(?:duration|length)[^\n]{0,30}?(\d+\s*(?:years?|months?))',
    ]
    
    for pattern in duration_patterns:
        m = re.search(pattern, desc_lower)
        if m:
            duration = m.group(1).strip()
            # Clean headers and verify it's duration text
            duration = re.sub(r'##[^#]+##', '', duration)
            duration = re.sub(r'\s+', ' ', duration).strip()
            
            if 5 < len(duration) < 100 and (
                'månad' in duration.lower() or 
                'år' in duration.lower() or 
                'month' in duration.lower() or
                'year' in duration.lower() or
                re.search(r'\d+', duration)
            ):
                budget_parts.append(f"Projekttid: {duration}")
                break
    
    if budget_parts:
        chunks.append({
            "heading": "Budget & Finansiering",
            "content": '\n'.join(budget_parts)
        })
    
    # === 2. ELIGIBILITY & VEM KAN SÖKA ===
    eligibility_parts = []
    
    # Look for "Vem kan söka" section in description
    vem_kan_pattern = r'vem\s+kan\s+söka[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)'
    m = re.search(vem_kan_pattern, description, re.IGNORECASE | re.DOTALL)
    if m:
        vem_text = m.group(1).strip()
        if len(vem_text) > 20:
            # Clean up
            vem_text = re.sub(r'\s+', ' ', vem_text)
            # Take first paragraph or up to 500 chars
            first_para = vem_text.split('\n\n')[0] if '\n\n' in vem_text else vem_text
            eligibility_parts.append(first_para[:500])
    
    # Also look in Snabbfakta section
    if 'snabbfakta' in desc_lower:
        snabb_start = desc_lower.find('snabbfakta')
        snabb_section = description[snabb_start:snabb_start+1000]
        
        # Look for eligibility keywords in Snabbfakta
        for kw in ['vem kan söka', 'sökberättigade', 'målgrupp']:
            if kw in snabb_section.lower():
                # Extract surrounding context
                kw_pos = snabb_section.lower().find(kw)
                context = snabb_section[kw_pos:kw_pos+300]
                # Clean up
                context = re.sub(r'\s+', ' ', context).strip()
                if len(context) > 30:
                    eligibility_parts.append(context)
                    break
    
    # Fallback: Look for common eligibility keywords
    if not eligibility_parts:
        keywords = ['forskare', 'universitet', 'högskola', 'forskningsinstitut', 'organisation', 'hälsouniversitet']
        for kw in keywords:
            if kw in desc_lower:
                # Find sentence containing keyword
                sentences = description.split('.')
                for sent in sentences:
                    if kw in sent.lower() and len(sent) > 30:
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
        r'(bakgrund och )?syfte[:\s]*(.*?)(?=\n##|\nvem\s+kan|$)',
        r'fokusområde[n]?[:\s]*(.*?)(?=\n##|\nvem\s+kan|$)',
        r'utlysningen\s+omfattar[:\s]*(.*?)(?=\n##|\nvem\s+kan|$)',
        r'om\s+utlysningen[:\s]*(.*?)(?=\n##|\nvem\s+kan|$)',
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
    
    # If no explicit scope found, try to extract first meaningful paragraph after title
    if not scope_parts:
        lines = description.split('\n')
        for i, line in enumerate(lines):
            # Skip title, deadline, headers
            if line.startswith('#') or 'deadline' in line.lower() or len(line) < 50:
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
    
    # === 4. VIKTIGA DATUM (Important Dates) ===
    date_parts = []
    
    if deadline:
        date_parts.append(f"Sista ansökningsdag: {deadline}")
    
    # Look for other important dates in timeline
    timeline_patterns = [
        r'öppnar[:\s]*(\d{1,2}\s+\w+(?:,?\s*\d{4})?)',
        r'beviljas[:\s]*(\d{1,2}\s+\w+(?:,?\s*\d{4})?)',
        r'projektstart[:\s]*(\d{1,2}\s+\w+(?:,?\s*\d{4})?)',
    ]
    
    for pattern in timeline_patterns:
        m = re.search(pattern, desc_lower)
        if m:
            date_text = m.group(1).strip()
            date_iso = swedish_date_to_iso(date_text)
            if date_iso:
                label = pattern.split('[')[0].capitalize()
                date_parts.append(f"{label}: {date_text}")
    
    if date_parts:
        chunks.append({
            "heading": "Viktiga datum",
            "content": '\n'.join(date_parts)
        })
    
    # === 5. ANSÖKAN & PROCESS (Application Process) ===
    app_process_parts = []
    
    # Enhanced patterns for application process
    app_patterns = [
        r'viktigt att veta innan du ansöker[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)',
        r'(?:ansökan|ansöker|hur söker|how to apply)[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)',
        r'(?:ansökningsprocess|application process)[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)',
        r'(?:så här gör du|steg för steg)[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)',
    ]
    
    for pattern in app_patterns:
        m = re.search(pattern, description, re.IGNORECASE | re.DOTALL)
        if m:
            app_text = m.group(1).strip()
            if len(app_text) > 30:
                app_text = re.sub(r'\s+', ' ', app_text)
                first_para = app_text.split('\n\n')[0] if '\n\n' in app_text else app_text
                app_process_parts.append(first_para[:800])
                break
    
    # Look for application portal info
    portal_patterns = [
        r'ansök(?:an)?\s+(?:via|genom|på)[:\s]*([^\n\.]{10,100})',
        r'ansökningsportal[:\s]*([^\n\.]{10,100})',
    ]
    
    for pattern in portal_patterns:
        m = re.search(pattern, desc_lower)
        if m and not app_process_parts:
            portal = m.group(1).strip()
            if len(portal) > 10:
                app_process_parts.append(f"Ansökan: {portal}")
                break
    
    # Extract requirements if mentioned
    if 'krav' in desc_lower or 'requirements' in desc_lower:
        req_pattern = r'(?:krav|requirements)[:\s]*(.*?)(?=\n##|\n\n[A-ZÅÄÖ]|$)'
        m = re.search(req_pattern, description, re.IGNORECASE | re.DOTALL)
        if m:
            req_text = m.group(1).strip()
            if 30 < len(req_text) < 300:
                req_text = re.sub(r'\s+', ' ', req_text)
                app_process_parts.append(f"Krav: {req_text}")
    
    if app_process_parts:
        chunks.append({
            "heading": "Ansökan & Process",
            "content": '\n\n'.join(app_process_parts)
        })
    
    return chunks


def scrape_detail_page(url: str) -> Optional[Dict[str, Any]]:
    """Scrapear en enskild utlysning med allt innehåll."""
    print(f"\n    Scrapear: {url}")
    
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
                        pass  # Knappen kan redan vara expanderad
                
                time.sleep(2)  # Vänta på expansion
            
            # Expandera klickbara H2-headers (som Snabbfakta)
            print(f"      🖱️  Expanderar klickbara H2-headers...")
            h2_headers = page.locator('h2')
            h2_count = h2_headers.count()
            
            clicked_h2 = 0
            for i in range(h2_count):
                try:
                    h2 = h2_headers.nth(i)
                    h2_text = h2.inner_text()
                    
                    # Försök klicka på H2:an
                    h2.click(timeout=2000)
                    clicked_h2 += 1
                    time.sleep(0.5)  # Vänta på expansion
                    
                    # Om det är Snabbfakta, vänta extra på att innehåll laddas
                    if 'snabbfakta' in h2_text.lower():
                        time.sleep(1)
                        print(f"         ✅ Expanderade Snabbfakta")
                except:
                    pass  
            
            if clicked_h2 > 0:
                print(f"         Klickade på {clicked_h2} H2-headers")
            
            time.sleep(3)  # Extra väntetid för alla expansioner
            
            # Hämta HTML
            html = page.content()
            browser.close()
            
            # Parsa med BeautifulSoup
            soup = BeautifulSoup(html, 'lxml')
            
            # Extrahera strukturerad information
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
    """Extraherar strukturerad information från Forte-sidan."""
    
    # === 1. TITEL ===
    h1 = soup.find('h1')
    title = h1.get_text(strip=True) if h1 else ''
    
    if not title:
        return None
    
    # === 2. BYGG RICH DESCRIPTION ===
    sections = []
    
    sections.append(f"# {title}\n")
    
    # Hitta main content
    main = soup.find('main') or soup.find('article') or soup.find(class_='content')
    
    if not main:
        return None
    
    # === 3. DEADLINE ===
    deadline = None
    deadline_text = None
    
    # METOD 1: Leta i timeline-grafen (mest pålitlig)
    # Leta efter "STÄNGER" följt av datum
    soup_text = soup.get_text()
    
    # Pattern: "2 december, 14.00" nära "STÄNGER"
    stanger_match = re.search(r'stänger\s+(\d{1,2}\s+\w+(?:,?\s*\d{4})?(?:,?\s*\d{2}\.\d{2})?)', soup_text, re.IGNORECASE)
    if stanger_match:
        deadline_text = stanger_match.group(1).strip()
        deadline = swedish_date_to_iso(deadline_text)
    
    # METOD 2: Leta efter explicit deadline-text
    if not deadline:
        for elem in soup.find_all(string=re.compile(r'(ansök senast|sista ansökningsdag|deadline)', re.IGNORECASE)):
            parent_text = elem.strip()
            if len(parent_text) > 10 and len(parent_text) < 200:
                deadline_text = parent_text
                deadline = swedish_date_to_iso(parent_text)
                if deadline:
                    break
    
    if deadline_text:
        sections.append(f"**Deadline:** {deadline_text}\n")
    
    # === 3.5. EXTRAHERA SNABBFAKTA (special - finns i div, inte h2) ===
    # Metod 1: Hitta H2 med id="h-Snabbfakta" och få innehåll från omgivande container
    snabb_h2 = soup.find('h2', id=lambda x: x and 'snabbfakta' in x.lower())
    
    if snabb_h2:
        # Gå upp flera nivåer för att hitta container med faktiskt innehåll
        container = snabb_h2.parent
        for _ in range(3):  # Gå upp max 3 nivåer
            if container:
                # Leta efter "Budgetram" i denna container
                budgetram_text = container.find(string=lambda t: t and 'budgetram' in t.lower())
                if budgetram_text:
                    # Hittade rätt container!
                    print(f"      📋 Hittade Snabbfakta-container")
                    
                    sections.append("\n## SNABBFAKTA\n")
                    
                    # Extrahera alla p-taggar från denna container
                    paragraphs = container.find_all('p')
                    snabb_lines = []
                    for p in paragraphs:
                        text = p.get_text(strip=True)
                        if text and len(text) > 5:
                            # Skippa navigation/TOC text
                            if 'innehåll på sidan' not in text.lower() and 'bakgrund och syfte' not in text.lower():
                                snabb_lines.append(text)
                    
                    if snabb_lines:
                        sections.append('\n\n'.join(snabb_lines[:15]))
                    break
                
                container = container.parent
    
    # === 4. EXTRAHERA ALLA SEKTIONER ===
    # Leta efter h2/h3 headers och deras innehåll
    headers = main.find_all(['h2', 'h3'])
    
    # SKIPPA "Innehåll på sidan" - det är bara innehållsförteckning
    skip_headers = ['innehåll på sidan', 'innehållsförteckning', 'table of contents']
    
    for header in headers:
        header_text = header.get_text(strip=True)
        
        # Skippa tomma eller innehållsförteckning
        if not header_text or len(header_text) < 3:
            continue
        
        if header_text.lower() in skip_headers:
            continue
        
        # Hitta allt innehåll efter denna header tills nästa header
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
                    if text and len(text) > 10:  # Skippa korta listor (TOC)
                        content_parts.append(f"• {text}")
            elif current.name == 'div':
                # Kolla om div innehåller paragrafer
                paras = current.find_all('p')
                for p in paras:
                    text = p.get_text(strip=True)
                    if text and len(text) > 10:
                        content_parts.append(text)
            
            current = current.find_next_sibling()
        
        # Lägg till sektion om det finns innehåll
        if content_parts:
            sections.append(f"\n## {header_text.upper()}\n")
            sections.append('\n\n'.join(content_parts))
    
    # === 5. OM INGA HEADERS HITTADES, TA ALLA PARAGRAFER ===
    if len(sections) < 3:
        paragraphs = main.find_all('p')
        if paragraphs:
            sections.append("\n## BESKRIVNING\n")
            for p in paragraphs:
                text = p.get_text(strip=True)
                if text and len(text) > 20:
                    sections.append(text)
    
    description = '\n'.join(sections)
    
    # === 6. EXTRAHERA BUDGET ===
    budget_amount = None
    budget_text = description.lower()
    
    # PRIORITERA BUDGETRAM (total budget) över bidragsbelopp (per project)
    # Leta efter budget i miljoner
    budget_patterns = [
        (r'budgetram[:\s]+omkring\s+(\d+(?:,\d+)?)\s*miljoner?\s*kronor', 1.0),  # "Budgetram: omkring 80 miljoner" - HÖGSTA PRIORITET
        (r'budgetram[:\s]+(\d+(?:,\d+)?)\s*miljoner?\s*kronor', 1.0),  # "Budgetram: 80 miljoner"
        (r'omkring\s+(\d+(?:,\d+)?)\s*miljoner?\s*kronor', 0.9),  # "omkring 20 miljoner kronor"
        (r'(\d+(?:,\d+)?)\s*miljoner?\s*kronor', 0.8),  # "80 miljoner kronor"
        (r'(\d+(?:,\d+)?)\s*mkr', 0.7),  # "5 mkr"
    ]
    
    best_match = None
    best_priority = 0
    
    for pattern, priority in budget_patterns:
        m = re.search(pattern, budget_text)
        if m and priority > best_priority:
            try:
                amount = m.group(1).replace(',', '.')
                parsed_amount = float(amount)
                # budget ska vara mellan 0.1 och 1000 miljoner
                if 0.1 <= parsed_amount <= 1000:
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
        # No deadline found - might be "kommande" (upcoming)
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
            'forte',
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


def scrape_forte():
    """Huvudfunktion för att scrapa Forte"""
    print("="*70)
    print("🥼 FORTE SCRAPER")
    print("="*70)
    print("✅ Budget & Finansiering extraction")
    print("✅ Behörighet & Vem kan söka")
    print("✅ Syfte & Fokusområden")
    print("✅ Viktiga datum")
    print("Strategi: Hämta lista → Scrapa detaljsida → Extrahera section_chunks\n")
    
    # STEG 1: Hämta lista med URLs
    urls = fetch_call_list_playwright()
    
    if not urls:
        print("\n❌ Inga utlysningar hittades")
        return
    
    print(f"\n✅ Hittade {len(urls)} unika utlysningar")
    print("\n" + "="*70)
    print("SCRAPEAR DETALJSIDOR")
    print("="*70)
    
    # STEG 2: Scrapa varje detaljsida
    saved = 0
    failed = 0
    skipped = 0
    with_chunks = 0
    
    for i, url in enumerate(urls, 1):
        print(f"\n[{i}/{len(urls)}]")
        
        call_data = scrape_detail_page(url)
        
        if call_data:
            if call_data.get('section_chunks'):
                chunk_count = len(call_data['section_chunks'])
                print(f"      📦 Section chunks: {chunk_count}")
            
            try:
                was_saved = save_call(call_data)
                
                if was_saved:
                    saved += 1
                    
                    #Count chunks only for saved calls
                    if call_data.get('section_chunks'):
                        with_chunks += 1
                    
                    print(f"      ✅ Sparad ({saved}/{len(urls)})")
                else:
                    skipped += 1
            except Exception as e:
                print(f"      ❌ Kunde inte spara: {e}")
                failed += 1
        else:
            failed += 1
        
        # Paus mellan requests
        time.sleep(2)
    
    print("\n" + "="*70)
    print(f"✅ KLART!")
    print(f"📊 Sparade: {saved}/{len(urls)} utlysningar")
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
    scrape_forte()