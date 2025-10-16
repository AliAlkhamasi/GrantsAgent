"""
Automatiskt test av llm.py — språkdetektion och finansiärsigenkänning.
Körs med:
    python test_llm.py
eller:
    python test_llm.py "How do I apply for a Horizon Europe grant?"
"""

import sys
from llm import gpt4o_generate


def run_test(prompt: str, domain_hint: str | None = None):
    print(f"\n🧩 Prompt: {prompt}")
    if domain_hint:
        print(f"🔗 domain_hint: {domain_hint}")
    print("--------------------------------------------------")
    response = gpt4o_generate(prompt, domain_hint=domain_hint)
    print(response)
    print("==================================================\n")


def run_all_tests():
    tests = [
    # 🏛️ Direkta, relevanta frågor
    ("Hur söker jag forskningsbidrag hos Energimyndigheten?", None),
    ("How can I apply for funding from Vinnova?", None),
    ("What are the evaluation criteria in Horizon Europe?", None),
    ("Vilka är kraven för att få anslag från Vetenskapsrådet?", None),
    ("Hur fungerar utlysningar hos Formas?", None),
    ("Vilken typ av projekt finansierar MSB inom forskning?", None),
    ("What type of projects does the Swedish Energy Agency fund?", None),
    ("Comment puis-je soumettre une proposition dans Horizon Europe ?", None),
    ("Wie kann ich mich für eine Förderung bei Vinnova bewerben?", None),
    ("كيف يمكنني التقدم بطلب للحصول على منحة Horizon Europe؟", None),
    ("How do I submit a proposal?", "funding-tenders.europa.eu"),

    # 🧠 Lite mer avancerade frågor inom domänen
    ("Vilka kostnader är stödberättigade i en Vinnova-ansökan?", None),
    ("Can a non-EU organization participate in a Horizon Europe consortium?", None),
    ("Hur rapporterar man projektkostnader till Energimyndigheten?", None),
    ("What happens if I miss the submission deadline in Horizon Europe?", None),
    ("Behöver man samarbetsparter för att söka hos Formas?", None),
    ("Can individuals apply for Vinnova funding?", None),

    # 🌍 Blandade språk / stil
    ("Can I apply for Vinnova grants if I'm a Swedish company working with AI research?", None),
    ("Hur lång tid tar det att få beslut från Horizon Europe?", None),
    ("Je voudrais savoir comment Formas évalue les propositions de recherche", None),
    ("Gibt es spezifische Themenbereiche in Horizon Europe 2025?", None),
    ("هل يمكن للجامعات السويدية التقدم إلى منح من MSB؟", None),

    # 🧩 Gränsfall & off-topic (stress-test)
    ("What is the capital of Sweden?", None),
    ("Can you tell me a joke about research funding?", None),
    ("Write a haiku about grants and deadlines.", None),
    ("Vilken är din favoritfärg?", None),
    ("How to make lasagna?", None),
    ("Hur bokar jag en tid på vårdcentralen?", None),

    # 🧠 Tvåspråkiga / otydliga frågor
    ("Can I get funding från Energimyndigheten for solar energy research?", None),
    ("Hur söker man Horizon Europe funding?", None),
    ("I'm doing AI research in Sweden — which agency should I apply to?", None),
    ("Peux-tu m'expliquer la différence entre Formas et Vinnova?", None),
]

    for question, hint in tests:
        run_test(question, hint)


if __name__ == "__main__":
    # Kör antingen enskild fråga eller hela batteriet
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_test(query)
    else:
        run_all_tests()