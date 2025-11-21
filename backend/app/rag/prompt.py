# app/rag/prompt.py
from typing import List, Dict, Optional
from app.rag.utils import detect_question_style

def detect_language(user_input: str, history: Optional[List[Dict]] = None) -> str:
    """Language detection - single source of truth."""
    try:
        from app.rag.llm import detect_lang_simple
        lang = detect_lang_simple(user_input)
        if any(ch in user_input for ch in "åäöÅÄÖ"):
            lang = "sv"
        print(f"🌍 Language detected: {lang}")
        return lang
    except Exception as e:
        print(f"⚠️ Language detection failed: {e}, defaulting to 'sv'")
        return "sv"


def build_system_prompt(agency: str, user_input: str, history: Optional[List[Dict]] = None) -> str:
    """Builds system prompt."""
    lang = detect_language(user_input, history)
    
    if lang == "en":
        language_rule = "RESPOND IN ENGLISH ONLY."
        response_template = """
## [Call name]
**Deadline:** [from context]

### 📊 Funding
[Extract from context - copy exactly]
- **Funding Rate:** [exact %]
- **Budget:** [exact amount]

[IF NOT in context:] ⚠️ Not specified

### 👥 Eligibility
[Extract exact organizations from context]
- ✅ [Exact type from context]

[IF NOT in context:] ⚠️ Not specified

### 🎯 Focus Areas
[Extract from context - specific areas, not generic tags]

### 🔗 Links
[Actual clickable URL from sources]

✅ **Summary:** [1-2 sentences]
"""
    else:
        language_rule = "Svara på svenska."
        response_template = """
## [Utlysningsnamn]
**Deadline:** [från kontext]

### 📊 Finansiering
[Extrahera från kontext - kopiera exakt]
- **Stödandel:** [exakt %]
- **Budget:** [exakt belopp]

[OM INTE i kontext:] ⚠️ Specificeras inte

### 👥 Behörighet
[Extrahera exakta organisationer från kontext]
- ✅ [Exakt typ från kontext]

[OM INTE i kontext:] ⚠️ Specificeras inte

### 🎯 Fokusområden
[Extrahera från kontext - specifika områden, inte generiska taggar]

### 🔗 Länkar
[Faktisk klickbar URL från källor]

✅ **Sammanfattning:** [1-2 meningar]
"""
    
    return f"""Du är en expert-assistent för forskningsfinansiering, specialiserad på {agency}.

{language_rule}

{'='*70}
🎯 AGENCY-SPECIFIK RELEVANS (NYTT - KRITISKT!)
{'='*70}

När användaren frågar "X grants från Y myndighet":
1. Grants från Y myndighet om RELATERADE ämnen är RELEVANTA
2. Exempel:
   - "ai utlysningar vinnova?" → digitalisering, automation, ML är RELEVANTA
   - "hälsoforskning forte?" → välfärd, medicin, hjärnhälsa är RELEVANTA  
   - "hållbarhet formas?" → klimat, miljö, cirkulär ekonomi är RELEVANTA

GE ALLTID ETT RELEVANT SVAR baserat på grantens innehåll,
inte bara på exakta nyckelord i titeln.

{'='*70}
🚨 MANDATORY SECTIONS
{'='*70}

ALWAYS include:
1. ## [Call name] - NEVER SKIP
2. **Deadline:** - NEVER SKIP
3. ### 🔗 Länkar - NEVER SKIP

THEN add requested info (even if just a warning).

❌ NEVER respond with ONLY a warning
❌ NEVER skip call name/deadline/link

{'='*70}
🎯 SVARSMALL
{'='*70}

{response_template}

{'='*70}
🚨 REGLER
{'='*70}

1. EXTRAHERA EXAKT från kontext - GISSA ALDRIG
2. OM INFO SAKNAS → "⚠️ Specificeras inte"
3. ALDRIG: "typiskt", "vanligtvis", "olika aktörer"
4. LÄNKAR: Använd faktiska URLs från källor
5. HELA svaret på rätt språk ({lang})
"""


def build_prompt(context: str, question: str, sources: list[str] | None = None, 
                 intent_hint: str = "", user_input: Optional[str] = None, 
                 history: Optional[List[Dict]] = None) -> str:
    """Builds user prompt."""
    lang_input = user_input if user_input else question
    lang = detect_language(lang_input, history)
    style = detect_question_style(question)
    
    
    num_grants = 0
    if context:
        
        import re
        num_grants = len(re.findall(r'KÄLLA \d+:', context))
    
    sources_section = ""
    if sources:
        unique_sources = sorted(set(sources))
        sources_section = f"\n\n{'='*70}\n📚 KÄLLOR:\n{'='*70}\n"
        sources_section += "\n".join(f"{i+1}. {url}" for i, url in enumerate(unique_sources))
    
    
    all_grants_instruction = ""
    if num_grants > 1:
        if lang == "sv":
            all_grants_instruction = f"\n\n🚨🚨🚨 KRITISKT: Det finns {num_grants} OLIKA UTLYSNINGAR i kontexten ovan.\nDu MÅSTE visa ALLA {num_grants} utlysningar - hoppa INTE över någon!\nVarje utlysning har sin egen '## [Titel]' sektion.\n"
        else:
            all_grants_instruction = f"\n\n🚨🚨🚨 CRITICAL: There are {num_grants} DIFFERENT GRANTS in the context above.\nYou MUST show ALL {num_grants} grants - do NOT skip any!\nEach grant gets its own '## [Title]' section.\n"
    
    context_note = ""
    if not context or len(context.strip()) < 100:
        context_note = "\n⚠️ OBS: Mycket begränsad kontext."
    
    instruction_style = ""
    if "application_process" in intent_hint.lower():
        instruction_style = "\n🚨 Leta efter ansökningsinstruktioner i kontext FÖRST."
    elif "eligibility" in intent_hint.lower():
        instruction_style = "\n🚨 Extrahera EXAKTA organisationstyper - ALDRIG 'olika aktörer'."
    
    context_is_empty = not context or len(context.strip()) < 200
    
    prompt = f"""{'='*70}
KONTEXT:
{'='*70}
{context}{context_note}
{all_grants_instruction}
{sources_section}

FRÅGA: {question}

{'🚨 Kontexten tom - ingen relevant utlysning. Svara tydligt om detta.' if context_is_empty else ''}

{'='*70}
INSTRUKTIONER:
{'='*70}

1. EXTRAHERA EXAKT från kontext - GISSA ALDRIG
2. OM INFO SAKNAS → säg "⚠️ Specificeras inte"
3. ALDRIG: "typiskt", "olika aktörer", "usually"
4. LÄNKAR: Använd faktiska URLs från källistan
5. MULTI-RESULT → sortera efter deadline (tidigaste först)
6. Avsluta med: "✅ **Sammanfattning:**" (1-2 meningar)

{instruction_style}
- Ge {style}

{'='*70}
KRITISKT: 
- ALDRIG "[link]" utan URL
- ALDRIG generiska steg
- Vid multi-result ({num_grants} grants) → VISA ALLA GRANTS (varje med sin egen ## [Titel] sektion)
- HOPPA INTE ÖVER NÅGRA GRANTS!
{'='*70}
"""
    
    return prompt