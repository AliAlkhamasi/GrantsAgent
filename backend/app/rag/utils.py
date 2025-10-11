def detect_question_style(question: str) -> str:
    """
    Analyserar frågan och avgör vilken typ av svar modellen ska ge.
    - Instruktioner för steg-för-steg-frågor (how/hur/etc)
    - Annars kort och naturligt svar.
    """

    how_words = [
        # Svenska
        "hur", "på vilket sätt", "instruktion", "steg",
        # Engelska
        "how", "steps", "instruction", "how to", "guide",
        # Arabiska
        "كيفية", "طريقة",
        # Tyska
        "wie", "schritte", "anleitung",
        # Spanska
        "cómo", "como hacer", "como puedo", "instrucciones", "pasos",
        # Portugisiska
        "como", "como fazer", "passos", "instruções",
        # Franska
        "comment", "comment faire", "étapes", "instruction",
        # Italienska
        "come", "come fare", "istruzioni", "passaggi",
        # Danska
        "hvordan", "vejledning",
        # Norska
        "hvordan", "veiledning",
        # Finska
        "miten", "ohjeet", "vaiheet",
        # Turkiska
        "nasıl", "talimat", "adım",
        # Hindi / Urdu
        "कैसे", "کیسے", "kaise",
        # Persiska
        "چگونه",
        # Ryska
        "как", "пошагово", "инструкция",
        # Japanska
        "どうやって", "方法", "手順",
        # Kinesiska (förenklad & traditionell)
        "如何", "怎么", "怎麼", "步骤", "步驟",
        # Koreanska
        "어떻게", "방법", "절차", "단계"
    ]

    q_lower = question.lower()
    if any(word in q_lower for word in how_words):
        return ("Ge en mycket detaljerad steg-för-steg-guide. "
        "Beskriv exakt vad användaren ska klicka på, vilka rubriker som ska öppnas, "
        "och länka till sidorna där det sker. "
        "Svara på samma språk som frågan.")
    return "Svara naturligt och koncist, på samma språk som frågan."