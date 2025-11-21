from __future__ import annotations
import asyncio, re, time, json
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

from app.db.db import get_connection

BASE = "https://www.vinnova.se"
LIST_URL = f"{BASE}/sok-finansiering/hitta-finansiering/?status=open&status=future&numberofhits=100&view=list"

SWEDISH_MONTHS = {
    "januari": 1, "februari": 2, "mars": 3, "april": 4, "maj": 5, "juni": 6,
    "juli": 7, "augusti": 8, "september": 9, "oktober": 10, "november": 11, "december": 12
}

KEYWORD_TAGS = {
    "ai": "AI",
    "artificiell intelligens": "AI",
    "digital": "digital",
    "digitalisering": "digital",
    "industri": "industri",
    "automation": "automation",
    "robot": "robotik",
    "produktion": "industri",
    "manufacturing": "industri",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119 Safari/537.36",
    "Accept-Language": "sv-SE,sv;q=0.9,en;q=0.8"
}


def swedish_date_to_iso(text: str) -> Optional[str]:
    t = re.sub(r"\s+", " ", (text or "").strip().lower())
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"\b(\d{1,2})\s+([a-zåäö]+)\s+(\d{4})\b", t)
    if m:
        day = int(m.group(1)); mon_name = m.group(2); year = int(m.group(3))
        mon = SWEDISH_MONTHS.get(mon_name)
        if mon and 1 <= day <= 31:
            return f"{year:04d}-{mon:02d}-{day:02d}"
    return None

def guess_tags(title: str, desc: str) -> List[str]:
    txt = f"{title} {desc}".lower()
    tags = []
    for kw, tag in KEYWORD_TAGS.items():
        if kw in txt and tag not in tags:
            tags.append(tag)
    return tags

def extract_application_section_vinnova(soup: BeautifulSoup) -> Optional[str]:
    """
    Extraherar innehållet från "Hur går det till att ansöka?" sektionen.
    Hanterar Vinnovas accordion-struktur där innehåll finns i 'more-info-content' divs.
    """
    # Hitta rätt heading
    target_headings = [
        "hur går det till att ansöka?",
        "hur går det till att ansöka",
        "så här ansöker ni",
        "så här ansöker du",
    ]
    
    for heading in soup.find_all(['h2', 'h3', 'h4']):
        heading_text = heading.get_text(strip=True).lower()
        
        if any(target in heading_text for target in target_headings):
            print(f"   🎯 Hittade ansökningssektion: '{heading.get_text(strip=True)}' (<{heading.name}>)")
            
            # Hitta accordion-containern (går uppåt i trädet)
            accordion_item = heading.find_parent('li', class_='step')
            if not accordion_item:
                # Försök hitta annan typ av container
                accordion_item = heading.find_parent(['div', 'section'])
            
            if accordion_item:
                print(f"   🔍 Hittade accordion container: <{accordion_item.name}>")
                
                # Leta efter more-info-content inom denna container
                content_div = accordion_item.find('div', class_='more-info-content')
                
                if content_div:
                    print(f"   ✅ Hittade more-info-content div")
                    
                    # Extrahera all text från denna div
                    content_parts = []
                    
                    # Hämta all text från paragrafer och listor
                    for elem in content_div.find_all(['p', 'li', 'h3', 'h4', 'h5']):
                        text = elem.get_text(' ', strip=True)
                        if len(text) > 10:
                            content_parts.append(text)
                    
                    if content_parts:
                        content = ' '.join(content_parts)
                        
                        # Rensa bort navigationselement och filstorlekar
                        content = re.sub(r'\(docx,\s*\d+\s*[kM]B\)', '', content)
                        content = re.sub(r'\(pdf,\s*\d+\s*[kM]B\)', '', content)
                        content = re.sub(r'ladda ner\s*$', '', content, flags=re.IGNORECASE)
                        content = re.sub(r'ansök här\s*$', '', content, flags=re.IGNORECASE)
                        content = re.sub(r'\s+', ' ', content)  # Normalisera whitespace
                        
                        print(f"   ✅ Extraherade {len(content)} tecken från ansökningssektionen")
                        return content.strip()
                else:
                    print(f"   ⚠️ Kunde inte hitta more-info-content div")
                    
                    # Fallback: Hämta all text från accordion_item
                    content = accordion_item.get_text(' ', strip=True)
                    if len(content) > 100:
                        content = re.sub(r'\s+', ' ', content)
                        print(f"   ⚙️ Fallback: Extraherade {len(content)} tecken från accordion item")
                        return content[:3000].strip()
    
    print("   ⚠️ Kunde inte hitta 'Hur går det till att ansöka?' sektion")
    return None

def extract_section_chunks_semantic(soup: BeautifulSoup, text: str) -> List[Dict[str, str]]:
    """
    Semantiskt extraherar strukturerade sektioner från Vinnova-sidor
    Matchar samma struktur som Formas, Energimyndigheten, etc.
    """
    chunks = []
    text_lower = text.lower()
    
    # Budget & Finansiering
    budget_patterns = [
        r'hur mycket kan ni söka\??[:\s]*(.{0,800})',
        r'hur stort bidrag[:\s]*(.{0,600})',
        r'bidragsbelopp[:\s]*(.{0,500})',
        r'finansiering[:\s]*(.{0,500})',
        r'stödandel[:\s]*(.{0,500})',
        r'vad kan ni söka för\??[:\s]*(.{0,800})',
    ]
    for pattern in budget_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            content = re.sub(r'\s+', ' ', content)
            # Truncate at natural break points
            for break_pattern in [r'\n\n', r'vem kan söka', r'behörighet', r'ansök']:
                parts = re.split(break_pattern, content, maxsplit=1, flags=re.IGNORECASE)
                if len(parts) > 1:
                    content = parts[0]
                    break
            chunks.append({
                "heading": "Budget & Finansiering",
                "content": content[:800]
            })
            print(f"   💰 Budget & Finansiering: {len(content)} tecken")
            break
    
    # Behörighet & Vem kan söka
    eligibility_patterns = [
        r'vem kan söka\??[:\s]*(.{0,800})',
        r'behörighet[:\s]*(.{0,600})',
        r'vilka kan söka[:\s]*(.{0,600})',
        r'krav för att söka[:\s]*(.{0,600})',
        r'vem kan ansöka[:\s]*(.{0,600})',
    ]
    for pattern in eligibility_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            content = re.sub(r'\s+', ' ', content)
            # Truncate at natural break points
            for break_pattern in [r'\n\n', r'hur mycket', r'ansök', r'viktiga datum']:
                parts = re.split(break_pattern, content, maxsplit=1, flags=re.IGNORECASE)
                if len(parts) > 1:
                    content = parts[0]
                    break
            chunks.append({
                "heading": "Behörighet & Vem kan söka",
                "content": content[:800]
            })
            print(f"   👥 Behörighet: {len(content)} tecken")
            break
    
    # Syfte & Inriktning
    purpose_patterns = [
        r'vad vill vi åstadkomma[:\s]*(.{0,800})',
        r'syfte[:\s]*(.{0,600})',
        r'inriktning[:\s]*(.{0,600})',
        r'fokusområden[:\s]*(.{0,600})',
        r'erbjudandet i korthet[:\s]*(.{0,800})',
    ]
    for pattern in purpose_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            content = re.sub(r'\s+', ' ', content)
            for break_pattern in [r'\n\n', r'vem kan söka', r'hur mycket']:
                parts = re.split(break_pattern, content, maxsplit=1, flags=re.IGNORECASE)
                if len(parts) > 1:
                    content = parts[0]
                    break
            chunks.append({
                "heading": "Syfte & Inriktning",
                "content": content[:800]
            })
            print(f"   🎯 Syfte: {len(content)} tecken")
            break
    
    # Viktiga datum
    dates_patterns = [
        r'viktiga datum[:\s]*(.{0,600})',
        r'tidsplan[:\s]*(.{0,500})',
        r'tidplan[:\s]*(.{0,500})',
    ]
    for pattern in dates_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            content = re.sub(r'\s+', ' ', content)
            chunks.append({
                "heading": "Viktiga datum",
                "content": content[:600]
            })
            print(f"   📅 Viktiga datum: {len(content)} tecken")
            break
    
    # Target "Hur går det till att ansöka?" section
    app_content = extract_application_section_vinnova(soup)
    
    if app_content:
        chunks.append({
            "heading": "Ansökan & Process",
            "content": app_content[:3000]
        })
        print(f"   📄 Ansökan & Process: {len(app_content)} tecken")
    
    return chunks

def extract_detail(url: str) -> Dict[str, Any]:
    print(f"🔎 Hämtar detaljer med Playwright: {url}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            locale="sv-SE",
            user_agent=HEADERS["User-Agent"],
            viewport={'width': 1920, 'height': 1080}
        )
        page = context.new_page()

        page.goto(url, wait_until="domcontentloaded", timeout=60000)

        # Cookie-banner
        for text in ["Godkänn", "Acceptera", "Tillåt alla", "Accept"]:
            try:
                page.get_by_role("button", name=text).click(timeout=2000)
                print("   🍪 Cookie-banner stängd")
                break
            except Exception:
                pass


        print("   🧩 Försöker expandera alla sektioner...")
        for attempt in range(5):
            clicked = page.evaluate('''() => {
                let count = 0;
                document.querySelectorAll('button[aria-expanded="false"]').forEach(btn => {
                    try {
                        btn.scrollIntoView({behavior:'instant', block:'center'});
                        btn.click();
                        count++;
                    } catch(e){}
                });
                return count;
            }''')
            print(f"   🔘 Klickade {clicked} stängda sektioner (försök {attempt+1})")
            if clicked == 0:
                break
            page.wait_for_timeout(2000)

        # Extra scrollning för lazy-loaded element
        for _ in range(10):
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(500)

        html = page.content()
        browser.close()

    soup = BeautifulSoup(html, "lxml")

    title_el = soup.find("h1")
    title = title_el.get_text(strip=True) if title_el else "Okänd titel"

    main = soup.find("main") or soup
    page_text = soup.get_text(" ", strip=True)

    section_chunks = extract_section_chunks_semantic(soup, page_text)
    
    # Fallback: Om inga semantiska chunks hittades, använd generisk extraktion
    if not section_chunks:
        print("   ⚠️ Ingen semantisk extraktion lyckades, använder generisk metod")
        for section in main.find_all(['section', 'div'], recursive=True):
            heading = None
            for h in section.find_all(['h2', 'h3'], limit=1):
                heading = h.get_text(strip=True)
                break
            text = section.get_text(" ", strip=True)
            if heading and len(text) > 30:
                section_chunks.append({"heading": heading, "content": text})

    # Extrahera beskrivning
    description_parts = []
    for section in main.find_all(['section', 'div'], recursive=True):
        text = section.get_text(" ", strip=True)
        if len(text) > 100:
            description_parts.append(text)
    
    description = "\n\n".join(description_parts)

    # Deadline-detektion
    deadline = None
    patterns = [
        r"stänger den\s+(\d{1,2}\s+[a-zåäö]+\s+\d{4})",
        r"ansök senast[:\s]+([^\n\r]+)",
        r"sista ansökningsdag[:\s]+([^\n\r]+)"
    ]
    for pattern in patterns:
        m = re.search(pattern, page_text, flags=re.IGNORECASE)
        if m:
            deadline = swedish_date_to_iso(m.group(1))
            break

    print(f"   📅 Deadline: {deadline or '❌ Ingen hittad'}")
    print(f"   🧩 Extraherade {len(section_chunks)} semantiska sektioner")
    print(f"   ✅ Beskrivning: {len(description)} tecken")

    return {
        "title": title,
        "description": description[:25000],
        "deadline": deadline,
        "section_chunks": section_chunks
    }


def upsert_call(row: Dict[str, Any]) -> None:
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT 1 FROM calls WHERE source = %s AND url = %s", ("vinnova", row["url"]))
        exists = cur.fetchone()

        if exists:
            cur.execute("""
                UPDATE calls
                SET title = %s,
                    description = %s,
                    deadline = %s,
                    taxonomy_tags = %s,
                    section_chunks = %s
                WHERE source = %s AND url = %s
            """, (
                row["title"],
                row.get("description", ""),
                row.get("deadline"),
                row.get("taxonomy_tags", []),
                json.dumps(row.get("section_chunks", [])),
                "vinnova",
                row["url"],
            ))
            print(f"🔄 Uppdaterade befintlig utlysning: {row['title'][:60]}...")
        else:
            cur.execute("""
                INSERT INTO calls (source, title, description, url, deadline, taxonomy_tags, section_chunks)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                "vinnova",
                row["title"],
                row.get("description", ""),
                row["url"],
                row.get("deadline"),
                row.get("taxonomy_tags", []),
                json.dumps(row.get("section_chunks", [])),
            ))
            print(f"✅ Lades till ny utlysning: {row['title'][:60]}...")

        conn.commit()

    except Exception as e:
        print(f"❌ DB-fel för {row.get('url')}: {e}")
    finally:
        cur.close()
        conn.close()

def collect_links_with_playwright(list_url: str) -> List[str]:
    links = set()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(user_agent=HEADERS["User-Agent"], locale="sv-SE")
        page = ctx.new_page()
        page.goto(list_url, wait_until="domcontentloaded", timeout=60000)

        # Cookie-banner
        for text in ["Godkänn", "Acceptera", "Tillåt alla", "Accept"]:
            try:
                page.get_by_role("button", name=re.compile(text, re.I)).click(timeout=3000)
                break
            except Exception:
                pass

        # Scrolla
        last_h = 0
        for _ in range(8):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(1.5)
            h = page.evaluate("document.body.scrollHeight")
            if h == last_h:
                break
            last_h = h

        anchors = page.query_selector_all('a[href*="/e/"]')
        print(f"   🔍 Hittade {len(anchors)} länkar med /e/")

        for a in anchors:
            href = a.get_attribute("href") or ""
            if not href or "/e/" not in href:
                continue
            if any(x in href for x in ["/om-oss", "/nyheter", "/kontakt", "/press"]):
                continue
            full = urljoin(BASE, href).strip()
            if "vinnova.se/e/" in full:
                links.add(full)

        print(f"   ✅ Accepterade {len(links)} länkar efter filtrering")

        ctx.close()
        browser.close()

    print(f"✅ Hittade {len(links)} giltiga länkar")
    return sorted(links)

def scrape_vinnova():
    print(f"🔎 Hämtar Vinnova-utlysningar …")
    print(f"🌐 Lista: {LIST_URL}")

    links = collect_links_with_playwright(LIST_URL)
    print(f"🔗 Hittade {len(links)} detaljlänkar")

    seen = 0
    for u in links:
        try:
            detail = extract_detail(u)
            tags = guess_tags(detail["title"], detail.get("description", ""))
            row = {
                "url": u,
                "title": detail["title"],
                "description": detail.get("description", ""),
                "deadline": detail.get("deadline"),
                "taxonomy_tags": tags,
                "section_chunks": detail.get("section_chunks", [])
            }
            upsert_call(row)
            seen += 1
            if seen % 5 == 0:
                print(f"… {seen} upsert:ade")
        except Exception as e:
            print(f"⚠️ Misslyckades för {u}: {e}")
    print(f"✅ Klar. Upsert:ade totalt {seen} utlysningar.")

if __name__ == "__main__":
    scrape_vinnova()