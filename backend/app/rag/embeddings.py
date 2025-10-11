from sentence_transformers import SentenceTransformer
import numpy as np

def get_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(model, texts):
    return model.encode(texts, show_progress_bar=True)