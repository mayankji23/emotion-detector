# emotion classifier: TF-IDF + Naive Bayes, mixed with a word list
#
# how it works: the trained model gives a probability for each emotion,
# and a hand-made word list (lexicon.py) also votes based on emotion words
# it finds. the two are blended 65/35 when the word list finds something
# solid, otherwise the model decides alone. negation ("not happy") flips
# the word's vote instead of counting it.

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
)

from .lexicon import lexicon_scores
from .preprocess import clean_text, preprocess, tokenize

MODEL_PATH = "model.pkl"
CLASSES = ["joy", "anger", "sadness", "fear", "surprise", "love"]

LEXICON_WEIGHT = 0.65  # word list counts a bit more than the model


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=preprocess,
            ngram_range=(1, 2),
            max_features=3000,
        )),
        ("clf", MultinomialNB()),
    ])


def train(path="data/emotions.csv", model_path=MODEL_PATH):
    df = pd.read_csv(path).dropna()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["emotion"], test_size=0.2, random_state=42,
        stratify=df["emotion"]
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    joblib.dump(pipe, model_path)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=CLASSES),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "model_path": model_path,
    }


def predict(texts, model_path=MODEL_PATH):
    pipe = joblib.load(model_path)
    probas = pipe.predict_proba(texts)
    classes = list(pipe.classes_)
    out = []
    for text, p in zip(texts, probas):
        nb = {c: float(prob) for c, prob in zip(classes, p)}
        toks = tokenize(clean_text(text))
        lex, hits, negated, flipped = lexicon_scores(toks)
        lex_total = sum(lex.values())
        # only let the word list vote if it found something real
        # (a single weak word shouldn't overrule the model).
        # a flipped negation ("not happy") always counts though.
        if lex_total >= 2 or flipped > 0:
            combined = {
                e: LEXICON_WEIGHT * (lex[e] / lex_total)
                   + (1.0 - LEXICON_WEIGHT) * nb.get(e, 0.0)
                for e in CLASSES
            }
        else:
            combined = {e: nb.get(e, 0.0) for e in CLASSES}
        top = max(combined, key=combined.get)
        out.append({
            "emotion": top,
            "probability": round(float(combined[top]), 3),
            "distribution": {e: round(float(combined[e]), 3) for e in CLASSES},
            "lexicon_hits": hits,
            "negation_detected": negated,
        })
    return out
