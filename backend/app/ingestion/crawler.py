import os
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import re
import hashlib
import pickle
from app.ingestion.kallor import ALL_URLS
from scipy.sparse import hstack  # <-- VIKTIGT: för att slå ihop word+char
import fitz
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import io, os

# ============== (NYTT) Selenium - valfritt fallback ==============
SELENIUM_OK = False
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    SELENIUM_OK = True
except Exception:
    SELENIUM_OK = False

USE_SELENIUM_DOMAINS = {
    "infrasweden.nu",
    "ec.europa.eu",
    "vr.se",
    "msb.se",
}

def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""
# ================================================================

# =========================
# 📂 SÖKVÄGAR
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # /backend/app/ingestion
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "data"))  # -> /backend/data
CACHE_DIR = os.path.join(DATA_DIR, "html_cache")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

def _cache_name(url: str) -> str:
    return os.path.join(CACHE_DIR, hashlib.md5(url.encode()).hexdigest() + ".html")

# =========================
# 🤖 LADDA XGBOOST-MODELL
# =========================
# Du kan låta de här peka på DATA_DIR om du vill; jag lämnar absoluta vägar som du hade.
VECT_PATH = "/Users/alia/Desktop/PROJECT/backend/data/relevance_vectorizer.pkl"
MODEL_PATH = "/Users/alia/Desktop/PROJECT/backend/data/relevance_model.pkl"

print(f"[Info] Laddar relevansmodell från: {MODEL_PATH}")
if not os.path.exists(VECT_PATH) or not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"❌ Kunde inte hitta relevansmodell.\nSaknas filer: {VECT_PATH} eller {MODEL_PATH}"
    )

with open(VECT_PATH, "rb") as f:
    vectorizer = pickle.load(f)
with open(MODEL_PATH, "rb") as f:
    relevance_model = pickle.load(f)

# Debug: skriv ut feature-dimensioner
def _print_vectorizer_dims(vec):
    try:
        if isinstance(vec, dict):
            wdim = len(vec["word"].get_feature_names_out())
            cdim = len(vec["char"].get_feature_names_out())
            print(f"[Debug] Vectorizer (dict) — Word: {wdim}, Char: {cdim}, Totalt: {wdim+cdim}")
        else:
            wdim = len(vec.get_feature_names_out())
            print(f"[Debug] Vectorizer (single) — Features: {wdim}")
    except Exception as e:
        print("[Debug] Kunde inte läsa feature names:", e)

_print_vectorizer_dims(vectorizer)

# Bygg features på samma sätt som vid träning (word + char)
def _vectorize_texts(texts):
    if isinstance(vectorizer, dict):
        Xw = vectorizer["word"].transform(texts)
        Xc = vectorizer["char"].transform(texts)
        return hstack([Xw, Xc])
    # Fallback om gammal pickle
    return vectorizer.transform(texts)

THRESHOLD = 0.25
def is_relevant(text: str) -> bool:
    """Klassificera relevans med samma feature-space som vid träning."""
    try:
        X = _vectorize_texts([text])
        proba = relevance_model.predict_proba(X)[:, 1]
        return float(proba[0]) >= THRESHOLD
    except Exception as e:
        print(f"[Fel relevansmodell]: {e}")
        return False

# =========================
# 🔧 HJÄLPMETODER
# =========================
def _selenium_get_html(url: str) -> str:
    if not SELENIUM_OK:
        return ""
    try:
        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        driver = webdriver.Chrome(options=opts)
        driver.set_page_load_timeout(45)
        driver.get(url)
        time.sleep(3)
        html = driver.page_source
        driver.quit()
        return html or ""
    except Exception as e:
        print(f"[SeleniumFel] {url}: {e}")
        try:
            driver.quit()
        except Exception:
            pass
        return ""

def fetch_html(url: str) -> str:
    cache_file = _cache_name(url)
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200:
            # ⬇️ NYTT: om svaret är en PDF – låt PDF-hanteringen ta över
            ct = r.headers.get("Content-Type", "").lower()
            if "application/pdf" in ct:
                return ""

            html = r.text
            if (len(html) < 1500 or "enable JavaScript" in html) and _domain(url) in USE_SELENIUM_DOMAINS:
                print(f"[⚙️ Selenium] {url} (requests gav tunt innehåll)")
                html = _selenium_get_html(url) or html
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(html)
            return html
        else:
            print(f"[Fel] Status {r.status_code} för {url}")
    except Exception as e:
        print(f"[Fel] Kunde inte hämta HTML {url}: {e}")
    if _domain(url) in USE_SELENIUM_DOMAINS:
        print(f"[⚙️ Selenium] Fallback aktiverad för {url}")
        html = _selenium_get_html(url)
        if html:
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(html)
            return html
    return ""

def find_pdfs_on_page(html: str, base_url: str) -> list:
    soup = BeautifulSoup(html, "html.parser")
    pdfs = []
    for link in soup.find_all("a", href=True):
        full = urljoin(base_url, link.get("href"))
        if full.lower().endswith(".pdf"):
            pdfs.append(full)
    return list(set(pdfs))

def download_pdf(url: str) -> str | None:
    name = url.split("/")[-1]
    path = os.path.join(PDF_DIR, name)
    if not os.path.exists(path):
        print(f"[DL] {url}")
        try:
            r = requests.get(url, timeout=40, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and int(r.headers.get("content-length", 0)) < 20_000_000:
                with open(path, "wb") as f:
                    f.write(r.content)
                return path
            else:
                print(f"[Fel] Kunde inte ladda ner {url}, status {r.status_code}")
        except Exception as e:
            print(f"[Fel PDF] {url}: {e}")
    else:
        return path
    return None

def pdf_to_text(path: str) -> str:
    """Extrahera text från PDF — med OCR-fallback och caching om texten verkar trasig."""
    cache_dir = os.path.join(DATA_DIR, "pdf_text")
    os.makedirs(cache_dir, exist_ok=True)
    base_name = os.path.basename(path)
    cache_file = os.path.join(cache_dir, base_name + ".txt")

    # ✅ 1. Kolla om text redan är cachelagrad
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"[CACHE] {os.path.basename(path)}: {len(text)} tecken från cache")
        return text

    # 🔍 2. Funktion för att upptäcka trasig text
    def _is_garbled(text: str) -> bool:
        letters = sum(ch.isalpha() for ch in text)
        ratio = letters / max(1, len(text))
        return ratio < 0.3  # mindre än 30% bokstäver = skumt

    # 🧩 3. Försök med PyMuPDF
    try:
        doc = fitz.open(path)
        all_text = []
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                all_text.append(text)
        full = "\n".join(all_text)
        if len(full) > 500 and not _is_garbled(full):
            print(f"[PDF→TEXT] {os.path.basename(path)}: {len(full)} tecken via PyMuPDF")
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(full)
            return full
        else:
            print(f"[PDF OCR] {os.path.basename(path)} — text oläslig, kör OCR...")
    except Exception as e:
        print(f"[Fel PDF→TEXT] {path}: {e}")
        full = ""

    # 🧠 4. OCR fallback
    try:
        images = convert_from_path(path, dpi=200)
        ocr_texts = []
        for img in images:
            text = pytesseract.image_to_string(img, lang="swe+eng")
            if len(text.strip()) > 30:
                ocr_texts.append(text)
        full_ocr = "\n".join(ocr_texts)
        print(f"[PDF OCR→TEXT] {os.path.basename(path)}: {len(full_ocr)} tecken via OCR ({len(images)} sidor)")

        # 💾 Spara OCR-resultatet i cache
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(full_ocr)
        return full_ocr
    except Exception as e:
        print(f"[Fel OCR] {path}: {e}")
        return ""

def chunk_text(text: str, max_len: int = 1000, min_len: int = 300):
    parts = re.split(r'(?:\n{2,}|#{1,6}\s)', text)
    chunks, current = [], ""
    for part in parts:
        sentences = re.split(r'(?<=[.!?])\s+', part)
        for s in sentences:
            if len(current) + len(s) + 1 > max_len:
                if len(current.strip()) >= min_len:
                    chunks.append(current.strip())
                current = s
            else:
                current += " " + s
    if current.strip():
        chunks.append(current.strip())
    return chunks

# =========================
# 🚀 CRAWLER + INDEX (komplett)
# =========================
def crawl_and_index(start_urls: list, model: SentenceTransformer):
    chunks = []

    for url in start_urls:

        # ⬇️ 1) Start-URL är direkt en PDF
        if url.lower().endswith(".pdf"):
            print(f"\n[Start-URL är PDF] {url}")
            path = download_pdf(url)
            if path:
                text = pdf_to_text(path)
                if text:
                    pdf_chunks = chunk_text(text)
                    relevanta = 0
                    for c in pdf_chunks:
                        if is_relevant(c):
                            relevanta += 1
                            chunks.append({"text": c, "source": url})
                    if relevanta == 0 and len(text) > 1000:
                        print(f"[Fallback] Inga relevanta sidor hittades, indexerar hela PDF:en: {url}")
                        for c in pdf_chunks:
                            chunks.append({"text": c, "source": url})
            # hoppa HTML-vägen för PDF-start-URL
            continue

        # --- Logga källa (oförändrat, bara utökat med vinnova.se i din fallback-lista nedan) ---
        if "vinnova.se" in url:
            print(f"\n🌐 [VINNOVA] Crawlar: {url}")
        elif "energimyndigheten.se" in url:
            print(f"\n🌐 [ENERGIMYNDIGHETEN] Crawlar: {url}")
        elif "ec.europa.eu" in url:
            print(f"\n🌐 [HORIZON EUROPE] Crawlar: {url}")
        elif "forte.se" in url:
            print(f"\n🌐 [FORTE] Crawlar: {url}")
        elif "strategiska.se" in url:
            print(f"\n🌐 [SSF] Crawlar: {url}")
        elif "vr.se" in url:
            print(f"\n🌐 [VETENSKAPSRÅDET] Crawlar: {url}")
        elif "msb.se" in url or "ncc-se.msb.se" in url:
            print(f"\n🌐 [MSB] Crawlar: {url}")
        elif "energiforsk.se" in url:
            print(f"\n🌐 [ENERGIFORSK] Crawlar: {url}")
        elif "produktion2030.se" in url:
            print(f"\n🌐 [PRODUKTION2030] Crawlar: {url}")
        elif "infrasweden" in url:
            print(f"\n🌐 [INFRASWEDEN] Crawlar: {url}")
        else:
            print(f"\n[Crawl] Besöker: {url}")

        # ⬇️ 2) Hämta HTML (din fetch_html har redan Content-Type-koll, men vi har en extra guard här)
        html = fetch_html(url)
        if not html:
            # Ingen HTML? Kanske en endpoint som returnerar PDF
            try:
                rh = requests.head(
                    url, timeout=20, allow_redirects=True,
                    headers={"User-Agent": "Mozilla/5.0"}
                )
                h_ct = rh.headers.get("Content-Type", "").lower()
                final_url = rh.url or url
            except Exception:
                h_ct = ""
                final_url = url

            if ("application/pdf" in h_ct) or final_url.lower().endswith(".pdf"):
                print(f"[HTML→PDF] {url} → {final_url}")
                path = download_pdf(final_url)
                if path:
                    text = pdf_to_text(path)
                    if text:
                        pdf_chunks = chunk_text(text)
                        relevanta = 0
                        for c in pdf_chunks:
                            if is_relevant(c):
                                relevanta += 1
                                chunks.append({"text": c, "source": final_url})
                        if relevanta == 0 and len(text) > 1000:
                            print(f"[Fallback] Inga relevanta sidor hittades, indexerar hela PDF:en: {final_url}")
                            for c in pdf_chunks:
                                chunks.append({"text": c, "source": final_url})
                continue  # klart med denna URL (PDF-fallet)

            # Fortfarande ingen HTML och ingen PDF → hoppa
            continue

        # 3) HTML → extrahera text och relevansfiltrera
        html_text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
        if is_relevant(html_text):
            for c in chunk_text(html_text):
                chunks.append({"text": c, "source": url})
        else:
            # ✅ Din tidigare fallback kvar: indexera hela sidan för kända källor
            if any(x in url for x in [
                "msb.se", "strategiska.se", "infrasweden", "energiforsk",
                "energimyndigheten.se", "ec.europa.eu", "vr.se", "vinnova.se", "produktion2030.se"
            ]):
                print(f"[Fallback] Indexerar hela sidan trots låg relevans: {url}")
                for c in chunk_text(html_text):
                    chunks.append({"text": c, "source": url})

        # 4) Leta PDF-länkar på sidan och behandla dem
        pdf_links = find_pdfs_on_page(html, url)
        if pdf_links:
            print(f"[Info] Hittade {len(pdf_links)} PDF:er på {url}")

        for pdf_url in pdf_links:
            path = download_pdf(pdf_url)
            if not path:
                continue

            text = pdf_to_text(path)
            if not text or len(text) < 200:
                print(f"[PDF Skippad – för lite text] {pdf_url}")
                continue

            pdf_chunks = chunk_text(text)
            relevanta = 0
            for c in pdf_chunks:
                if is_relevant(c):
                    relevanta += 1
                    chunks.append({"text": c, "source": pdf_url})

            if relevanta == 0:
                if len(text) > 1000:
                    print(f"[Fallback] Inga relevanta sidor hittades, men indexerar hela PDF:en ({len(text)} tecken)")
                    for c in pdf_chunks:
                        chunks.append({"text": c, "source": pdf_url})
                else:
                    print(f"[Ignorerad PDF] {pdf_url} — inga relevanta sidor och för kort för fallback.")

    # --- Efter allt ---
    if not chunks:
        print("❌ Inga relevanta dokument hittades.")
        return None, None

    print(f"[Index] Skapar embeddings för {len(chunks)} textbitar...")
    embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))
    print("[Index] Klart!")
    return index, chunks

# =========================
# 🧩 KÖR SJÄLVSTÄNDIGT
# =========================
if __name__ == "__main__":
    print("🚀 Startar crawling och indexering...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index, chunks = crawl_and_index(ALL_URLS, model)

    if index is not None:
        faiss.write_index(index, os.path.join(DATA_DIR, "faiss.index"))
        with open(os.path.join(DATA_DIR, "chunks.pkl"), "wb") as f:
            pickle.dump(chunks, f)
        print(f"✅ Index sparat! {len(chunks)} textbitar inlagda i {DATA_DIR}")
    else:
        print("❌ Inga relevanta dokument hittades.")