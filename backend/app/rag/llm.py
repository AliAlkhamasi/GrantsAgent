import os
import openai
from dotenv import load_dotenv
import re
from prompt import build_system_prompt

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")


_wordcache = {}

def _has_word(text_lower_spaced: str, word: str) -> bool:
    # Robust ordmatchning med ordgränser, cachear kompilerade regexar
    key = f"\\b{re.escape(word.strip())}\\b"
    rx = _wordcache.get(key)
    if rx is None:
        rx = re.compile(key)
        _wordcache[key] = rx
    return bool(rx.search(text_lower_spaced))

def detect_lang_simple(text: str) -> str:
    t = text.strip()
    low = f" {t.lower()} "  # pad för ordgränser

    # --- Skriftbaserad detektion först ---
    # Arabiska (finare: skilj ut fa/ur)
    if re.search(r"[\u0600-\u06FF]", t):
        if re.search(r"[پچژگکۀ۰-۹‌]", t):  # persiska särdrag + ZWNJ
            return "fa"
        if re.search(r"[ےٹڈڑںھ]", t):     # urdu särdrag
            return "ur"
        return "ar"

    # Devanagari → hi
    if re.search(r"[\u0900-\u097F]", t):
        return "hi"

    # Kyrilliska → ru
    if re.search(r"[\u0400-\u04FF]", t):
        return "ru"

    # Hangul → ko
    if re.search(r"[\u1100-\u11FF\uAC00-\uD7AF]", t):
        return "ko"

    # Japanska → kana
    if re.search(r"[\u3040-\u30FF]", t):
        return "ja"

    # CJK ideografer → zh/ja
    if re.search(r"[\u4E00-\u9FFF]", t):
        if re.search(r"[\u3040-\u30FF]", t):
            return "ja"
        return "zh"

    # --- Latinbaserade språk (diakriter + nyckelord) ---
    # Tyska: umlaut/ß ELLER >=2 tyska funktionsord
    # German special phrase
    if re.search(r"\bgibt es\b", low):
        return "de"
    german_fun = sum(_has_word(low, w) for w in ["der", "die", "das", "nicht", "und", "gibt"])
    # Trigga tyska bara på ß, Ü/ü, eller minst 2 funktionsord (inkl. 'gibt')
    if "ß" in t or re.search(r"[Üü]", t) or german_fun >= 2:
        return "de" 

    # Franska
    if re.search(r"[àâçéèêëîïôûùüÿœ]", t) or any(_has_word(low, w) for w in ["bonjour", "comment", "proposition", "évaluer", "soumettre", "appel"]):
        return "fr"

    # Spanska
    if re.search(r"[áéíóúñÁÉÍÓÚÑ]", t) or any(_has_word(low, w) for w in ["cómo", "como", "instrucciones", "pasos", "¿cómo"]):
        return "es"

    # Portugisiska
    if re.search(r"[áéíóúãõçÁÉÍÓÚÃÕÇ]", t) or any(_has_word(low, w) for w in ["instruções", "passos", "como fazer", "como"]):
        return "pt"

    # Italienska (parenteser för tydlighet)
    if re.search(r"[àèéìòóù]", t) or any(_has_word(low, w) for w in ["come", "istruzioni", "passaggi"]):
        return "it"

    # Norska före danska (båda har æ/ø, men norsk-ord väger tyngst)
    if re.search(r"[æøÆØ]", t) or any(_has_word(low, w) for w in ["hvordan", "veiledning"]):
        # Finns 'veiledning' eller norsk stavning? klassas som no
        if any(_has_word(low, w) for w in ["hvordan", "veiledning"]):
            return "no"
        # annars vänta och låt danska få chansen nedan

    # Danska
    if re.search(r"[æøÆØ]", t) or _has_word(low, "vejledning"):
        return "da"

    # Svenska – använd 'å' eller tydliga svenska nyckelord (undvik ä/ö som även finns i tyska)
    if "å" in low or any(w in low for w in ["hur", "vilka", "vilken", "vilket", "behöver",
        "ansökan", "utlysning", "finansiering", "myndigheten"]):
        return "sv"

    # Finska
    if any(_has_word(low, w) for w in ["miten", "ohjeet", "vaiheet"]):
        return "fi"

    # Turkiska
    if re.search(r"[çğıİşÇĞŞ]", t) or any(_has_word(low, w) for w in ["nasıl", "talimat", "adım"]):
        return "tr"

    # Engelska default
    return "en"

def lang_name(code: str) -> str:
    # Svenska namn på språken för prompten
    return {
        "sv": "svenska",
        "en": "engelska",
        "fr": "franska",
        "de": "tyska",
        "es": "spanska",
        "pt": "portugisiska",
        "it": "italienska",
        "da": "danska",
        "no": "norska",
        "fi": "finska",
        "tr": "turkiska",
        "hi": "hindi",
        "ur": "urdu",
        "fa": "persiska",
        "ar": "arabiska",
        "ru": "ryska",
        "ja": "japanska",
        "zh": "kinesiska",
        "ko": "koreanska",
    }.get(code, code)



# -------------------------------------------------
# 🔍 Hjälpfunktion: Identifiera relevant finansiär
# -------------------------------------------------
def detect_agency(query: str, domain_hint: str | None = None) -> str:
    """
    Försöker lista ut vilken finansiär frågan gäller.
    Baserar sig på frågetext + domännamn.
    """

    agencies = {
        # 🇸🇪 Svenska
        "vinnova": "Vinnova",
        "energimyndigheten": "Energimyndigheten",
        "formas": "Formas",
        "forte": "Forte",
        "vr": "Vetenskapsrådet",
        "msb": "Myndigheten för samhällsskydd och beredskap",
        "energiforsk": "Energiforsk",
        "produktion2030": "Produktion2030",
        "infrasweden": "InfraSweden",
        "ssf": "Stiftelsen för Strategisk Forskning",
        "vetenskapsrådet": "Vetenskapsrådet",
        "swedish research council": "Vetenskapsrådet",
        "swedish energy agency": "Energimyndigheten",
        # 🇪🇺 EU / Horizon Europe
        "horizon": "Horizon Europe",
        "cordis": "Horizon Europe",
        "funding-tenders": "Horizon Europe",
        "ec.europa.eu": "Horizon Europe",
    }

    q = query.lower()
    if domain_hint:
        domain_hint = domain_hint.lower()

    for key, name in agencies.items():
        if key in q or (domain_hint and key in domain_hint):
            return name

    return "svenska och europeiska forskningsfinansiärer"


# -------------------------------------------------
# 💬 Full response (icke-streaming)
# -------------------------------------------------
def gpt4o_generate(
    prompt: str,
    model: str = "gpt-4o-mini",
    lang: str = "auto",
    domain_hint: str | None = None,
) -> str:
    """
    Hämtar ett komplett svar från GPT-4o-mini, med dynamiskt språk
    och automatisk finansiärsdetektion.
    """
    try:
        agency = detect_agency(prompt, domain_hint)

        if lang.lower() == "auto":
            lang = detect_lang_simple(prompt)
        language_rule = f"Svara strikt på {lang_name(lang)} och spegla användarens språk."

        system_prompt = build_system_prompt(agency, language_rule)
            
        print(f"🧭 Agency detected: {agency}")
        print(f"🌐 Lang mode: {lang}")  
        response = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"⚠️ Fel vid anrop till GPT-4o: {e}"


# -------------------------------------------------
# ⚡ Streaming version (token för token)
# -------------------------------------------------
def gpt4o_generate_stream(
    prompt: str,
    model: str = "gpt-4o-mini",
    lang: str = "auto",
    domain_hint: str | None = None,
):
    """
    Strömmar svar token för token från GPT-4o-mini,
    med dynamiskt språk och automatisk finansiärsdetektion.
    """
    try:
        agency = detect_agency(prompt, domain_hint)

        if lang.lower() == "auto":
            lang = detect_lang_simple(prompt)
        language_rule = f"Svara strikt på {lang_name(lang)} och spegla användarens språk."

        system_prompt = build_system_prompt(agency, language_rule)

        # Debug
        print(f"🧭 Agency detected: {agency}")
        print(f"🌐 Lang: {lang}")

        stream = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if hasattr(delta, "content") and delta.content:
                yield delta.content

    except Exception as e:
        yield f"⚠️ Fel vid anrop till GPT-4o: {e}"