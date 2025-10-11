import os
import openai
from dotenv import load_dotenv
load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")

# --- Hel svar-funktion (används i /chat) ---
def gpt4o_generate(prompt: str, model: str = "gpt-4o-mini") -> str:
    """
    Hämtar ett komplett svar från GPT-4o-mini.
    """
    try:
        response = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Du är en expert på svenska forskningsbidrag och Vinnova."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=1500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Fel vid anrop till GPT-4o: {e}"


# --- Streaming version (token för token, med språkstöd) ---
def gpt4o_generate_stream(prompt: str, model: str = "gpt-4o-mini", lang: str = "sv"):
    """
    Strömmar svar token för token från GPT-4o-mini, med dynamiskt språk.
    """
    try:
        # 🧠 Dynamisk systemprompt beroende på språk
        system_prompt = (
            "Du är en expert på svenska forskningsbidrag och Vinnova. Svara på svenska."
            if lang == "sv"
            else f"Du är en expert på svenska forskningsbidrag och Vinnova. "
                 f"Svara på {lang}-språket (t.ex. tyska, koreanska, franska etc.), "
                 f"men behåll svenska myndighetsnamn och organisationsnamn oförändrade."
        )

        stream = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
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