import os
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv
load_dotenv()
# Initiera OpenAI-klient
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

def embed(model, texts):
    """
    Returnerar embeddings för en lista av texter.
    Ignorerar 'model'-argumentet (för bakåtkompatibilitet).
    Använder OpenAI text-embedding-3-small.
    """
    if not isinstance(texts, list):
        texts = [texts]

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    vectors = [np.array(d.embedding, dtype=np.float32) for d in response.data]
    return vectors