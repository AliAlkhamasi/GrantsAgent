# app/scrapers/tillvaxt_scraper.py
"""
Tillväxtverket Scraper
Strukturerad extraction av Budget, Behörighet, Syfte, Viktiga datum
Playwright för JavaScript-filter
Pagination handling
"""

import requests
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

BASE_URL = "https://tillvaxtverket.se"
# URL med filter för Pågående + Kommande
LIST_URL = f"{BASE_URL}/tillvaxtverket/sokfinansiering/utlysningar.1139.html?sv.target=12.2a2ae249185be5f310ffb1d&sv.12.2a2ae249185be5f310ffb1d.route=/&category_65457b6e-4ac9-4b6c-9f53-03995aa4e4a0=Pågående%7CKommande"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
}

# Svenska månader
SWEDISH_MONTHS = {
    "januari": 1, "februari": 2, "mars": 3, "april": 4,
    "maj": 5, "juni": 6, "juli": 7, "augusti": 8,
    "september": 9, "oktober": 10, "november": 11, "december": 12
}

# Keywords för tagging
KEYWORD_TAGS = {
    "företag": "företagsutveckling",
    "innovation": "innovation",
    "tillväxt": "tillväxt",
    "regional": "regional utveckling",
    "export": "export",
    "digitalisering": "digitalisering",
    "hållbar": "hållbarhet",
    "grön": "grön omställning",
    "kompetens": "kompetensutveckling",
    "cirkulär": "cirkulär ekonomi",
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
    
    # Svenska format: "15 mars 2025" eller "13 januari 2026"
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


def is_deadline_valid(deadline_str: Optional[str]) -> bool:
    """Kollar om deadline är i framtiden."""
    if not deadline_str:
        return True
    
    try:
        deadline_date = datetime.strptime(deadline_str, '%Y-%m-%d').date()
        today = date.today()
        return deadline_date >= today
    except:
        return True


def guess_tags(title: str, desc: str) -> List[str]:
    """Gissar relevanta tags."""
    text = f"{title} {desc}".lower()
    tags = []
    for keyword, tag in KEYWORD_TAGS.items():
        if keyword in text and tag not in tags:
            tags.append(tag)
    return tags


def extract_section_chunks(soup: BeautifulSoup, text: str) -> List[Dict[str, str]]:
    """
    Extraherar strukturerade sections från Tillväxtverket-sidan.
    """
    chunks = []
    
    # === BUDGET & FINANSIERING ===
    budget_parts = []
    
    # "Hur mycket kan ni få i stöd?"
    budget_match = re.search(r'hur mycket kan ni få i stöd\?[:\s]*(.{0,500})', text, re.IGNORECASE | re.DOTALL)
    if budget_match:
        budget_text = budget_match.group(1).strip()
        # Ta första meningen/stycket
        budget_text = budget_text.split('\n')[0][:300]
        if budget_text:
            budget_parts.append(f"Stödnivå: {budget_text}")
    
    # Leta efter belopp
    amount_patterns = [
        r'(\d+(?:[,\s]\d{3})*(?:[,\.]\d+)?)\s*(?:miljoner?|mkr|kr|euro|eur)',
        r'max(?:imalt)?\s+(\d+)\s*(?:%|procent)',
    ]
    for pattern in amount_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches[:2]:
            budget_parts.append(f"Belopp: {match}")
    
    if budget_parts:
        chunks.append({
            "heading": "Budget & Finansiering",
            "content": '\n'.join(budget_parts)
        })
    
    # === BEHÖRIGHET & VEM KAN SÖKA ===
    eligibility_parts = []
    
    # "Vem kan söka?"
    eligibility_match = re.search(r'vem kan söka\?[:\s]*(.{0,500})', text, re.IGNORECASE | re.DOTALL)
    if eligibility_match:
        eligibility_text = eligibility_match.group(1).strip()
        # Ta första stycket
        eligibility_text = eligibility_text.split('\n')[0][:400]
        if eligibility_text:
            eligibility_parts.append(eligibility_text)
    
    # Leta efter nyckelord
    eligibility_keywords = [
        r'((?:små|medelstora|stora)\s+företag)',
        r'(universitet(?:en)?|högskol(?:or|a))',
        r'(kommun(?:er|en)?)',
        r'(region(?:er|en)?)',
        r'(organisationer?)',
        r'(föreningar?)',
    ]
    for pattern in eligibility_keywords:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches[:5]:
            if match not in ' '.join(eligibility_parts):
                eligibility_parts.append(f"• {match}")
    
    if eligibility_parts:
        chunks.append({
            "heading": "Behörighet & Vem kan söka",
            "content": '\n'.join(eligibility_parts)
        })
    
    # === SYFTE & INRIKTNING ===
    purpose_parts = []
    
    # "Vad handlar erbjudandet om?"
    purpose_match = re.search(r'vad handlar erbjudandet om\?[:\s]*(.{0,800})', text, re.IGNORECASE | re.DOTALL)
    if purpose_match:
        purpose_text = purpose_match.group(1).strip()
        # Ta första 2-3 meningar
        sentences = re.split(r'[.!?]\s+', purpose_text)
        purpose_text = '. '.join(sentences[:3])[:600]
        if purpose_text:
            purpose_parts.append(purpose_text)
    
    # "Vad kan ni söka för?"
    what_match = re.search(r'vad kan ni söka för\?[:\s]*(.{0,500})', text, re.IGNORECASE | re.DOTALL)
    if what_match:
        what_text = what_match.group(1).strip()
        what_text = what_text.split('\n')[0][:400]
        if what_text:
            purpose_parts.append(f"Projekttyper: {what_text}")
    
    if purpose_parts:
        chunks.append({
            "heading": "Syfte & Inriktning",
            "content": '\n\n'.join(purpose_parts)
        })
    
    # === VIKTIGA DATUM ===
    date_parts = []
    
    # Leta efter datum-relaterad info
    date_patterns = [
        r'(öppnar[:\s]+.{0,50})',
        r'(stänger[:\s]+.{0,50})',
        r'(sista\s+ans[oö]kningsdag[:\s]+.{0,50})',
        r'(ans[oö]k\s+senast[:\s]+.{0,50})',
        r'(beslut[:\s]+.{0,50})',
    ]
    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches[:3]:
            date_parts.append(match.strip())
    
    if date_parts:
        chunks.append({
            "heading": "Viktiga datum",
            "content": '\n'.join(date_parts)
        })
    
    # === ANSÖKAN & PROCESS ===    
    app_parts = []
    
    # Look for "Så ansöker ni" section
    app_match = re.search(r'så ansöker ni[:\s]*(.{0,1000})', text, re.IGNORECASE | re.DOTALL)
    if app_match:
        app_text = app_match.group(1).strip()
        # Clean up and limit length
        app_text = re.sub(r'\s+', ' ', app_text)
        if len(app_text) > 50:
            app_parts.append(app_text[:800])
    
    # Also look for "Hur ansöker" as fallback
    if not app_parts:
        app_match2 = re.search(r'hur ansöker[:\s]*(.{0,800})', text, re.IGNORECASE | re.DOTALL)
        if app_match2:
            app_text = app_match2.group(1).strip()
            app_text = re.sub(r'\s+', ' ', app_text)
            if len(app_text) > 50:
                app_parts.append(app_text[:800])
    
    if app_parts:
        chunks.append({
            "heading": "Ansökan & Process",
            "content": '\n\n'.join(app_parts)
        })
    
    return chunks


def fetch_calls_playwright() -> List[Dict[str, Any]]:
    """
    Hämtar utlysningar med Playwright.
    Använder URL med filter-parametrar för Pågående + Kommande.
    """
    print(f"Startar Playwright för Tillväxtverket...")
    
    all_calls = []
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            print(f"   Laddar: {LIST_URL[:80]}...")
            print(f"   🎯 Filter: Pågående + Kommande (från URL)")
            page.goto(LIST_URL, timeout=60000, wait_until='domcontentloaded')
            print("   ✅ Sida laddad")
            
            # Stäng cookie-banner
            try:
                page.get_by_role("button", name=re.compile("godkänn|acceptera|tillåt", re.I)).click(timeout=2000)
                print("   🍪 Cookie-banner stängd")
            except:
                pass
            
            time.sleep(3)
            
            # Räkna utlysningar
            initial_count = page.locator('a[href*="/utlysningar/"]').count()
            print(f"   📊 Hittade {initial_count} utlysningar på första sidan")
            
            # Hitta pagination
            print("\n   📄 Analyserar pagination...")
            try:
                max_page = page.evaluate('''() => {
                    const pageLinks = Array.from(document.querySelectorAll('.pagination a, .pager a, nav a, [class*="pag"] a'));
                    const numbers = pageLinks
                        .map(link => parseInt(link.textContent.trim()))
                        .filter(n => !isNaN(n));
                    return Math.max(...numbers, 1);
                }''')
                
                print(f"      📊 Hittade {max_page} sidor totalt")
                
            except Exception as e:
                print(f"      ⚠️ Kunde inte hitta pagination: {e}")
                max_page = 1
            
            # Samla länkar från alla sidor
            seen_urls = set()
            
            for current_page in range(1, min(max_page + 1, 10)):
                print(f"\n   📄 Sida {current_page}/{max_page}")
                
                # Scrolla för att ladda innehåll
                for _ in range(5):
                    page.evaluate("window.scrollBy(0, 500)")
                    time.sleep(0.5)
                
                # Samla länkar
                html = page.content()
                soup = BeautifulSoup(html, 'lxml')
                page_calls = parse_calls_from_html(soup)
                
                new_count = 0
                for call in page_calls:
                    if call['url'] not in seen_urls:
                        seen_urls.add(call['url'])
                        all_calls.append(call)
                        new_count += 1
                
                print(f"      ✅ Hittade {new_count} nya utlysningar (totalt: {len(all_calls)})")
                
                if current_page >= max_page:
                    break
                
                # Klicka nästa sida
                try:
                    next_page_num = current_page + 1
                    clicked = False
                    
                    # 1. Försök klicka direkt på sidnummer
                    try:
                        page.click(f'a:text-is("{next_page_num}")', timeout=3000)
                        clicked = True
                        print(f"      🖱️ Klickade sida {next_page_num}")
                    except:
                        pass
                    
                    # 2. Försök klicka "Nästa"-knapp
                    if not clicked:
                        try:
                            page.click('a:has-text("Nästa"), a:has-text("›"), a:has-text(">")', timeout=3000)
                            clicked = True
                            print(f"      🖱️ Klickade 'Nästa'")
                        except:
                            pass
                    
                    if not clicked:
                        print(f"      ⚠️ Kunde inte klicka vidare")
                        break
                    
                    time.sleep(2)
                    
                except Exception as e:
                    print(f"      ⚠️ Pagination-fel: {e}")
                    break
            
            browser.close()
            
    except Exception as e:
        print(f"   ❌ Playwright-fel: {e}")
    
    return all_calls


def parse_calls_from_html(soup: BeautifulSoup) -> List[Dict[str, Any]]:
    """Parsar utlysningar från HTML."""
    calls = []
    links = soup.select('a[href*="/utlysningar/"]')
    
    for link in links:
        href = link.get('href', '')
        if not href or href.endswith('/utlysningar/') or href.endswith('/utlysningar'):
            continue
        
        if not href.startswith('http'):
            href = f"{BASE_URL}{href}" if href.startswith('/') else f"{BASE_URL}/{href}"
        
        title = link.get_text(strip=True)
        if not title or len(title) < 5:
            continue
        
        calls.append({
            'title': title,
            'url': href,
            'description': '',
            'deadline': None,
        })
    
    # Deduplicate
    seen = set()
    unique_calls = []
    for call in calls:
        if call['url'] not in seen:
            seen.add(call['url'])
            unique_calls.append(call)
    
    print(f"   ✅ Hittade {len(unique_calls)} utlysningar")
    return unique_calls


def fetch_call_details(url: str) -> Dict[str, Any]:
    """
    Hämtar detaljerad info med section_chunks.
    """
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            try:
                page.goto(url, timeout=60000, wait_until='domcontentloaded')
                time.sleep(2)
            except PlaywrightTimeout:
                print(f"      ⚠️ Timeout, försöker requests...")
                browser.close()
                return fetch_call_details_requests(url)
            except Exception as e:
                print(f"      ⚠️ Error: {e}")
                browser.close()
                return fetch_call_details_requests(url)
            
            # Hämta HTML
            html = page.content()
            browser.close()
            
            soup = BeautifulSoup(html, 'lxml')
            
            # Hitta main content
            main = soup.find('main') or soup.find('article') or soup
            
            # Bygg beskrivning från alla paragrafer
            paragraphs = main.find_all('p')
            description_parts = []
            
            for p in paragraphs:
                text = p.get_text(' ', strip=True)
                if len(text) > 30:
                    description_parts.append(text)
            
            # Lägg till listor
            for ul in main.find_all(['ul', 'ol']):
                items = ul.find_all('li')
                if items:
                    list_text = '\n'.join(f"• {li.get_text(' ', strip=True)}" for li in items)
                    description_parts.append(list_text)
            
            description = '\n\n'.join(description_parts)
            
            # === EXTRAHERA SECTION_CHUNKS ===
            full_text = main.get_text()
            section_chunks = extract_section_chunks(soup, full_text)
            
            # Deadline
            deadline = None
            
            # "Öppnar DD månad YYYY"
            m = re.search(r'öppnar\s+(\d{1,2}\s+[a-zåäö]+\s+\d{4})', full_text, re.IGNORECASE)
            if m:
                deadline = swedish_date_to_iso(m.group(1))
            
            if not deadline:
                patterns = [
                    r'sista\s+ans[oö]kningsdag[:\s]+([^\n]+)',
                    r'ans[oö]k\s+senast[:\s]+([^\n]+)',
                    r'stänger[:\s]+([^\n]+)',
                ]
                for pattern in patterns:
                    m = re.search(pattern, full_text, re.IGNORECASE)
                    if m:
                        deadline = swedish_date_to_iso(m.group(1))
                        if deadline:
                            break
            
            # Debug output
            print(f"      ✅ Hämtade {len(description)} tecken")
            if section_chunks:
                print(f"      📦 Section chunks: {len(section_chunks)}")
                # Show what we extracted
                for chunk in section_chunks:
                    if 'budget' in chunk['heading'].lower():
                        content_preview = chunk['content'][:150]
                        print(f"      💰 Budget: {content_preview}")
                    elif 'behörighet' in chunk['heading'].lower() or 'vem kan' in chunk['heading'].lower():
                        content_preview = chunk['content'][:100]
                        print(f"      👥 Behörighet: {content_preview}")
            if deadline:
                print(f"      📅 Deadline: {deadline}")
            
            return {
                'description': description[:10000],
                'deadline': deadline,
                'section_chunks': section_chunks,
            }
            
    except Exception as e:
        print(f"      ⚠️ Fel: {e}")
        return {'description': '', 'deadline': None, 'section_chunks': []}


def fetch_call_details_requests(url: str) -> Dict[str, Any]:
    """Fallback: Hämta med requests om Playwright timeout:ar."""
    try:
        print(f"      🔄 Försöker med requests istället...")
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        
        soup = BeautifulSoup(resp.text, 'lxml')
        main = soup.find('main') or soup
        
        # Beskrivning
        paragraphs = main.find_all('p')
        description = '\n\n'.join(
            p.get_text(' ', strip=True) 
            for p in paragraphs 
            if len(p.get_text(strip=True)) > 30
        )
        
        # Section chunks
        full_text = main.get_text()
        section_chunks = extract_section_chunks(soup, full_text)
        
        # Deadline
        deadline = None
        patterns = [
            r'öppnar\s+(\d{1,2}\s+[a-zåäö]+\s+\d{4})',
            r'sista\s+ans[oö]kningsdag[:\s]+([^\n]+)',
            r'stänger[:\s]+([^\n]+)',
        ]
        for pattern in patterns:
            m = re.search(pattern, full_text, re.IGNORECASE)
            if m:
                deadline = swedish_date_to_iso(m.group(1))
                if deadline:
                    break
        
        return {
            'description': description[:10000],
            'deadline': deadline,
            'section_chunks': section_chunks,
        }
        
    except Exception as e:
        print(f"      ❌ Requests fallback failed: {e}")
        return {'description': '', 'deadline': None, 'section_chunks': []}


def save_call(call: Dict[str, Any]) -> bool:
    """Sparar call med section_chunks."""
    conn = get_connection()
    cur = conn.cursor()
    
    try:
        # Try UPDATE first, then INSERT if not exists
        cur.execute("""
            UPDATE calls 
            SET title = %s,
                description = %s,
                deadline = %s,
                taxonomy_tags = %s,
                section_chunks = %s
            WHERE url = %s
        """, (
            call['title'],
            call.get('description', ''),
            call.get('deadline'),
            call.get('taxonomy_tags', []),
            json.dumps(call.get('section_chunks', [])),
            call['url'],
        ))
        
        if cur.rowcount == 0:
            # No rows updated, so INSERT
            cur.execute("""
                INSERT INTO calls (source, title, description, url, deadline, taxonomy_tags, section_chunks)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                'tillvaxtverket',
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
        print(f"      ❌ DB-fel: {e}")
        conn.rollback()
        return False
    finally:
        cur.close()
        conn.close()


def scrape_tillvaxtverket():
    """Huvudfunktion för att scrapa Tillväxtverket."""
    print("="*70)
    print("🏢 TILLVÄXTVERKET SCRAPER ")
    print("="*70)
    print("✅ Budget & Finansiering extraction")
    print("✅ Behörighet & Vem kan söka")
    print("✅ Syfte & Inriktning")
    print("✅ Viktiga datum")
    print("Filter: PÅGÅENDE + KOMMANDE\n")
    
    # Hämta från listsidan med Playwright
    calls = fetch_calls_playwright()
    
    if not calls:
        print("\n❌ Inga utlysningar hittades")
        return
    
    print(f"\n✅ Hittade {len(calls)} utlysningar\n")
    
    # Hämta detaljer och spara
    saved = 0
    skipped = 0
    with_chunks = 0
    
    for i, call in enumerate(calls, 1):
        print(f"[{i}/{len(calls)}] {call['title'][:60]}")
        
        # Hämta fullständig beskrivning med Playwright
        details = fetch_call_details(call['url'])
        
        # Uppdatera
        if details.get('description') and len(details['description']) > len(call.get('description', '')):
            call['description'] = details['description']
        
        if details.get('deadline') and not call.get('deadline'):
            call['deadline'] = details['deadline']
        
        if details.get('section_chunks'):
            call['section_chunks'] = details['section_chunks']
            with_chunks += 1
        
        # Filtrera på deadline
        if call.get('deadline') and not is_deadline_valid(call.get('deadline')):
            print(f"   ⏭️ Skippar (deadline passerad)")
            skipped += 1
            continue
        
        # Tagga
        call['taxonomy_tags'] = guess_tags(call['title'], call.get('description', ''))
        
        # Spara
        try:
            if save_call(call):
                saved += 1
                deadline_str = call.get('deadline', 'Kommande (datum ej angivet)')
                print(f"   ✅ Sparad ({saved}/{len(calls)}) | Deadline: {deadline_str}")
        except Exception as e:
            print(f"   ❌ Fel: {e}")
        
        time.sleep(0.5)
    
    print("\n" + "="*70)
    print(f"✅ KLART! Sparade {saved} utlysningar")
    print(f"🚀 Med section_chunks: {with_chunks}/{saved} ({100*with_chunks/saved if saved > 0 else 0:.1f}%)")
    if skipped > 0:
        print(f"⏭️  Skippade: {skipped} stängda utlysningar")
    print(f"📊 Totalt hittade: {len(calls)}")
    print("\n📜 Nästa steg:")
    print("   python -m app.embeddings.generate_embeddings")
    print("="*70)


if __name__ == "__main__":
    scrape_tillvaxtverket()