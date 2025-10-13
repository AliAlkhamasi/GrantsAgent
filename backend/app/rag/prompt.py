from app.rag.utils import detect_question_style

def build_prompt(
    context: str,
    question: str,
    lang: str = "sv",
    sources: list[str] | None = None,
    intent_hint: str = ""
) -> str:
    """
    Bygger en prompt baserat på kontext och fråga.
    Behåller numrerade steg, klickvägar och fallback-text.
    Kan ta emot en källista (URLs) och en liten intent-hint.
    """
    style = detect_question_style(question)

    # 🌍 Språkanpassning (behåll myndighetsnamn på svenska)
    translation_instruction = ""
    if lang and lang.lower() != "sv":
        translation_instruction = (
            f"\n\n🌍 Frågan är ställd på språket {lang.upper()}. "
            f"Om kontexten är på svenska, översätt innehållet till detta språk i ditt svar. "
            f"Behåll svenska myndighets- och programnamn (t.ex. Vinnova, Energimyndigheten, Vetenskapsrådet, InfraSweden) oförändrade."
        )

    # Källblock för klickbara länkar
    src_block = ""
    if sources:
        uniq = sorted(set(sources))
        src_block = (
            "KÄLLOR (använd ENDAST dessa URL:er när du länkar; uppfinn aldrig egna):\n"
            + "\n".join(f"- {u}" for u in uniq) + "\n"
        )

    return f"""
Du är en expert på svenska och europeiska forskningsbidrag och innovationsfinansiering
(t.ex. Vinnova, Energimyndigheten, Horizon Europe, InfraSweden, Forte, VR, SSF, MSB).

Du får relevant text från dokument och webbsidor nedan.
Du ska:
- använda **endast denna kontext** när du svarar,
- svara **konkret och handlingsinriktat**,
- inkludera **exakta klickvägar, rubriker och länktexter** när det går,
- lägga till **tydliga steg med numrering** (1, 2, 3...),
- **lägga in klickbara länkar** i formen `[länktext](EXAKT_URL)` när URL:er finns,
- **EFTER VARJE NUMRERAT STEG**: lägg en **klickbar källa** `[Källa](EXAKT_URL)` hämtad från KONTEKST (välj den mest specifika URL:en),
- vid **punktlistor** (behörighet/konsortiekrav/rapportering): lägg en **klickbar källa efter varje punkt** när möjligt,
- uppfinn **aldrig egna URL:er** (använd *KÄLLOR*).

⚠️ Om informationen saknas i kontexten: skriv
"⚠️ Jag hittar tyvärr inte informationen i det material jag har."

Svara på samma språk som frågan.
Ge {style}
{translation_instruction}
{intent_hint}

---
KONTEKST:
{context}

{src_block}FRÅGA:
{question}

Om frågan är av typen “hur” (instruktionsbaserad):
ge en **praktisk steg-för-steg-guide** som visar var man ska klicka,
vilka sidor man ska gå till, och vilka fält man ska fylla i,
med **klickbara källor** efter varje konkret steg när det går.
"""