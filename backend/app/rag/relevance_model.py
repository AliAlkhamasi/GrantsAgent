import os
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np
from scipy.sparse import hstack

def train_model():
    # --- Sökvägar ---
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, "..", "..", "data", "relevant_training.csv")
    VECT_PATH = os.path.join(BASE_DIR, "..", "..", "data", "relevance_vectorizer.pkl")
    MODEL_PATH = os.path.join(BASE_DIR, "..", "..", "data", "relevance_model.pkl")

    # --- Ladda & städa data ---
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"].isin(["0", "1"])]
    df["label"] = df["label"].astype(int)

    # 🧹 Rensa dubbletter automatiskt (normaliserar texten först)
    df["text_norm"] = (
        df["text"]
        .str.strip()
        .str.lower()
        .str.replace(r"[.!?]$", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )
    before = len(df)
    dups = df.duplicated(subset=["text_norm"]).sum()
    df = df.drop_duplicates(subset=["text_norm"]).drop(columns=["text_norm"])
    after = len(df)
    print(f"🧹 Rensade {dups} dubbletter ({before} → {after} rader)")

    # --- Summera datamängden ---
    print(f"📊 Laddade {len(df)} rader — {df['label'].sum()} st relevanta (1) och {(df['label']==0).sum()} irrelevanta (0)")

    X = df["text"]
    y = df["label"]

    # --- Dela upp i träning/test ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Vektorisera text med både word- och char-ngrams ---
    print("🔤 Skapar word- och char-ngrams ...")
    word_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    char_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=3000)

    X_train_word = word_vectorizer.fit_transform(X_train)
    X_test_word  = word_vectorizer.transform(X_test)
    X_train_char = char_vectorizer.fit_transform(X_train)
    X_test_char  = char_vectorizer.transform(X_test)

    # Kombinera båda representationerna (TRÄNING & TEST)
    X_train_vec = hstack([X_train_word, X_train_char])
    X_test_vec  = hstack([X_test_word,  X_test_char])

    # --- Debug: visa dimensioner ---
    try:
        wdim = len(word_vectorizer.get_feature_names_out())
        cdim = len(char_vectorizer.get_feature_names_out())
        print(f"[Debug] Word-features: {wdim}, Char-features: {cdim}, Totalt: {wdim + cdim}")
    except Exception:
        pass

    # --- Träna modell (tweakade hyperparametrar) ---
    model = XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        max_depth=4,          # lite grundare träd, undviker överträning
        learning_rate=0.2,    # lite mer aggressivt
        n_estimators=300,     # fler träd
        scale_pos_weight=1.2  # ger lite mer vikt åt klassen 1 (relevant)
    )
    model.fit(X_train_vec, y_train)

    # --- Utvärdera med justerad sannolikhetströskel ---
    y_proba = model.predict_proba(X_test_vec)[:, 1]
    threshold = 0.35  # lägre tröskel → fångar fler relevanta
    y_pred = (y_proba >= threshold).astype(int)

    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    accuracy  = accuracy_score(y_test, y_pred)

    print(f"📊 Tröskel:   {threshold}")
    print(f"📊 Precision: {precision:.2f}")
    print(f"📊 Recall:    {recall:.2f}")
    print(f"📊 Accuracy:  {accuracy:.2f}")

    # --- Debug: visa vilka relevanta som missades ---
    missed = X_test[(y_test == 1) & (y_pred == 0)]
    if len(missed) > 0:
        print("\n⚠️ Missade relevanta exempel:")
        for m in missed:
            print(" -", m)
    else:
        print("\n✅ Modellen hittade alla relevanta i testet!")

    # --- Spara modellen & vectorizer ---
    # SPARA BÅDA VECTORIZERS I EN DICT:
    vectorizer = {"word": word_vectorizer, "char": char_vectorizer}
    with open(VECT_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print("✅ Klar! Sparade relevance_model.pkl och relevance_vectorizer.pkl")

# 🧠 Lägg till denna klass så att modellen kan laddas och användas för scoring
class RelevanceModel:
    """Liten wrapper runt XGB-modellen för att kunna ladda och score:a text."""

    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer

    @classmethod
    def load(cls, model_path):
        import os, pickle
        base_dir = os.path.dirname(model_path)
        vect_path = os.path.join(base_dir, "relevance_vectorizer.pkl")

        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(vect_path, "rb") as f:
            vectorizer = pickle.load(f)

        return cls(model, vectorizer)

    def score(self, query, text):
        """Beräkna relevans mellan query och text med samma TF-IDF som träningen."""
        from scipy.sparse import hstack
        word_vec = self.vectorizer["word"].transform([text])
        char_vec = self.vectorizer["char"].transform([text])
        X = hstack([word_vec, char_vec])
        proba = self.model.predict_proba(X)[0, 1]
        return float(proba)

if __name__ == "__main__":
    train_model()
    