# Contributing

Thanks for looking at this project. It started as a college NLP mini
project, so contributions that keep it small, readable, and honest about
its accuracy are the most welcome.

## Getting set up

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python3 train.py                 # creates model.pkl (not committed)
python3 app.py                   # web app at http://127.0.0.1:5000
# or: python3 demo.py            # terminal demo
```

Run everything from the project root — the dataset and model paths are
relative to it.

## Where things live

- `nlp_emo/preprocess.py` — cleaning, tokenization, stopword removal.
- `nlp_emo/lexicon.py` — the hand-built weighted word list, phrases, and
  negation handling.
- `nlp_emo/model.py` — TF-IDF + Naive Bayes pipeline and the 65/35
  lexicon/model blending.
- `gen_data.py` — regenerates `data/emotions.csv` deterministically
  (fixed seed). Edit the templates/natural sentences here rather than
  hand-editing the CSV, or your changes will be overwritten on the next
  regeneration.

The README's "Approach" section explains how the pieces fit together.

## Making changes

- **Lexicon edits:** keep weights on the existing 1–3 scale (3 = strong
  signal, 1 = weak/context-dependent). Check the word is not already in
  the lexicon under another emotion before adding it — a duplicate key
  silently overwrites the earlier entry. If a word genuinely carries two
  emotions, put both in one entry, e.g. `"scream": {"anger": 1, "fear": 1}`.
- **Dataset edits:** keep the six classes balanced (currently 260
  sentences each). After regenerating, re-run `python3 train.py` and note
  the new held-out accuracy in your pull request.
- **Accuracy claims:** do not update the numbers in the README unless you
  measured them the same way they were measured before (stratified 80/20
  split via `train.py`, plus realistic unseen sentences). The dataset is
  partly template-generated, so held-out accuracy flatters the model —
  keep that caveat intact.
- **Style:** plain, readable Python with short comments. No new
  dependencies unless they clearly earn their place.

## Checking your change

There is no automated test suite yet, so please verify manually:

1. `python3 train.py` runs and prints the classification report.
2. `python3 demo.py` — try a clear sentence for each of the six emotions,
   plus a negation case such as "I am not happy at all" (should not come
   back as joy).
3. `python3 app.py` — submit a sentence and check the score bars, word
   clues, and pipeline trace all render.

Adding automated tests for preprocessing and negation handling would be a
genuinely useful contribution.

## Please don't commit

- `model.pkl` or any other trained artifact (regenerate with `train.py`).
- Virtual environments, `__pycache__`, or `.env` files — the `.gitignore`
  already covers these.
