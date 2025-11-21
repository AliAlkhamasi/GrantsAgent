import os
import re
import openai
from dotenv import load_dotenv
from app.rag.prompt import build_system_prompt

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

_wordcache = {}

def _has_word(text_lower_spaced: str, word: str) -> bool:
    key = f"\\b{re.escape(word.strip())}\\b"
    rx = _wordcache.get(key)
    if rx is None:
        rx = re.compile(key)
        _wordcache[key] = rx
    return bool(rx.search(text_lower_spaced))

def detect_lang_simple(text: str) -> str:
    """Detekterar språk."""
    t = text.strip()
    low = f" {t.lower()} "
    
    if re.search(r"[\u0600-\u06FF]", t):
        if re.search(r"[پچژگکیېۀ-۹‌]", t): return "fa"
        if re.search(r"[ٹڈیںۓ]", t): return "ur"
        return "ar"
    
    if re.search(r"[\u0900-\u097F]", t): return "hi"
    if re.search(r"[\u0400-\u04FF]", t): return "ru"
    if re.search(r"[\u1100-\u11FF\uAC00-\uD7AF]", t): return "ko"
    if re.search(r"[\u3040-\u30FF]", t): return "ja"
    if re.search(r"[\u4E00-\u9FFF]", t):
        return "ja" if re.search(r"[\u3040-\u30FF]", t) else "zh"
    
    if re.search(r"\bgibt es\b", low): return "de"
    german_fun = sum(_has_word(low, w) for w in ["der", "die", "das", "nicht", "und"])
    if "ß" in t or re.search(r"[Üü]", t) or german_fun >= 2: return "de"
    
    if re.search(r"[àâçéèêëîïôûùüÿœ]", t) or any(_has_word(low, w) for w in ["bonjour", "comment"]): return "fr"
    if re.search(r"[áéíóúñÁÉÍÓÚÑ]", t) or any(_has_word(low, w) for w in ["cómo", "como"]): return "es"
    if re.search(r"[áéíóúãõçÁÉÍÓÚÃÕÇ]", t) or any(_has_word(low, w) for w in ["instruções"]): return "pt"
    if re.search(r"[àèéìòóù]", t) or any(_has_word(low, w) for w in ["come", "istruzioni"]): return "it"
    
    if re.search(r"[æøÆØ]", t):
        if any(_has_word(low, w) for w in ["hvordan", "veiledning"]): return "no"
        if _has_word(low, "vejledning"): return "da"
    
    # Svenska
    if "å" in low or any(w in low for w in ["hur", "vilka", "behöver", "ansökan", "utlysning", "finansiering", "stöd", "bidrag"]): 
        return "sv"
    
    if any(_has_word(low, w) for w in ["miten", "ohjeet"]): return "fi"
    if re.search(r"[çğıİşÇĞŞ]", t): return "tr"
    
    return "en"

def lang_name(code: str) -> str:
    return {
        "sv": "svenska", "en": "engelska", "fr": "franska", "de": "tyska",
        "es": "spanska", "pt": "portugisiska", "it": "italienska",
        "da": "danska", "no": "norska", "fi": "finska", "tr": "turkiska",
        "hi": "hindi", "ur": "urdu", "fa": "persiska", "ar": "arabiska",
        "ru": "ryska", "ja": "japanska", "zh": "kinesiska", "ko": "koreanska",
    }.get(code, code)

def detect_agency(query: str, domain_hint: str | None = None) -> str:
    agencies = {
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
        "horizon": "Horizon Europe",
        "cordis": "Horizon Europe",
        "funding-tenders": "Horizon Europe",
        "ec.europa.eu": "Horizon Europe",
        "tillvaxtverket": "Tillväxtverket",
    }
    
    q = query.lower()
    if domain_hint:
        domain_hint = domain_hint.lower()
    
    for key, name in agencies.items():
        if key in q or (domain_hint and key in domain_hint):
            return name
    
    return "svenska och europeiska forskningsfinansiärer"


def gpt4o_generate(
    prompt: str,
    model: str = "gpt-4o-mini",
    lang: str = "auto",
    domain_hint: str | None = None,
) -> str:
    """Genererar komplett svar med optimerade parametrar."""
    try:
        agency = detect_agency(prompt, domain_hint)
        
        if lang.lower() == "auto":
            lang = detect_lang_simple(prompt)
        
        if lang == "sv":
            language_rule = "SVARA PÅ SVENSKA."
        elif lang == "en":
            language_rule = "RESPOND IN ENGLISH ONLY."
        else:
            language_rule = f"Respond in {lang_name(lang)} only."
        
        system_prompt = build_system_prompt(agency, language_rule)
        
        print(f"🧭 Agency: {agency}, Lang: {lang}")
        
        response = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
            max_tokens=3500,
            top_p=0.95,
        )
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        return f"⚠️ Fel vid LLM-anrop: {e}"


def gpt4o_generate_stream(
    prompt: str,
    model: str = "gpt-4o-mini",
    lang: str = "auto",
    domain_hint: str | None = None,
    original_query: str | None = None,
):
    """Strömmar svar token för token."""
    try:
        query_for_detection = original_query if original_query else prompt
        agency = detect_agency(query_for_detection, domain_hint)
        
        if lang.lower() == "auto":
            lang = detect_lang_simple(query_for_detection)
        
        
        if lang == "sv":
            language_rule = "SVARA PÅ SVENSKA."
        elif lang == "en":
            language_rule = "RESPOND IN ENGLISH ONLY."
        else:
            language_rule = f"Respond in {lang_name(lang)} only."
        
        system_prompt = build_system_prompt(agency, language_rule)
        
        print(f"🧭 Agency: {agency}, Lang: {lang}")
        
        stream = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
            max_tokens=3500,
            top_p=0.95,
            stream=True,
        )
        
        for chunk in stream:
            delta = chunk.choices[0].delta
            if hasattr(delta, "content") and delta.content:
                yield delta.content
    
    except Exception as e:
        yield f"⚠️ Fel vid LLM-anrop: {e}"