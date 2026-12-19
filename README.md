# Emotion Detector

A six-class emotion classifier for English text, built as an NLP mini
project. Given a sentence, it predicts one of **joy, anger, sadness, fear,
surprise, or love**, shows a score for every class, and explains which
words drove the prediction.

It is a hybrid system: a hand-built emotion lexicon and a trained
TF-IDF + Multinomial Naive Bayes model vote together, with negation
handling so that "not happy" does not count as joy. A small Flask web app
and a terminal demo are included.

## Overview

Most beginner sentiment projects only separate positive from negative.
This project goes a step further with multi-class classification across
six emotions. The trained model only knows words it saw during training,
so a curated lexicon covers everyday emotion words that may never appear
in the training data. Blending the two makes the classifier noticeably
more robust on realistic, unseen sentences than the model alone.

## Approach

Text passes through a small, inspectable pipeline:

1. **Cleaning** — lowercase the text and strip URLs, HTML tags, and
   punctuation.
2. **Tokenization** — split the cleaned text into word tokens.
3. **Stopword removal** — drop words such as "the" and "is" that carry
   no emotional signal.
4. **TF-IDF vectorization** — convert tokens (unigrams and bigrams, up to
   3,000 features) into weighted numeric features.
5. **Multinomial Naive Bayes** — produce a probability for each of the
   six emotions.
6. **Lexicon scoring** — a hand-built lexicon of 631 weighted entries
   covering 623 unique emotion words (plus a small set of multi-word
   phrases such as "out of the blue") independently scores the raw
   tokens. Strong words weigh more:
   for example, "furious" is a stronger anger signal than "annoyed".

### Hybrid blending

When the lexicon finds a solid signal, the final score for each emotion
is a weighted blend:

```
final score = 0.65 × lexicon score + 0.35 × Naive Bayes probability
```

If the lexicon finds nothing substantial (a single weak word should not
overrule the model), the Naive Bayes probabilities are used on their own.

### Negation handling

Negation is checked on the raw token stream, before stopwords are
removed. When a negation word such as "not", "never", or "no" appears
within two tokens before an emotion word, that word's vote is flipped
instead of counted as-is: "not happy" counts toward sadness, "not sad"
toward joy, and "not afraid" toward joy. Weaker negations (for example
"cannot" in "I cannot tolerate this") suppress the word without
flipping it.

## Dataset

`data/emotions.csv` contains **1,560 labelled sentences — 260 per
emotion**, evenly balanced across the six classes. The dataset combines
template-generated sentences with hand-written, realistic examples
(everyday situations such as exams, traffic, family, and work).
`gen_data.py` regenerates the dataset deterministically (fixed random
seed), so the data in the repository can be reproduced exactly.

## Measured results

- **92.31% accuracy** on 312 held-out sentences (a stratified 80/20
  train–test split of the 1,560-sentence dataset).
- **92.6% (50/54)** on a separate set of realistic, unseen sentences
  written outside the dataset's templates.

**Caveat:** the held-out figure should be read with care. Because much
of the dataset is template-generated, held-out sentences share templates
and vocabulary with the training data, so 92.31% overstates how the
classifier would perform on arbitrary real-world text. The 50/54 result
on realistic unseen sentences is the more meaningful indicator, and even
that is a small sample. These numbers demonstrate that the pipeline
works; they are not a claim of production-grade accuracy.

Running `python3 train.py` reproduces the split, prints a classification
report and confusion matrix, and saves the trained model. Note that the
92.31% figure is the TF-IDF + Naive Bayes pipeline evaluated on its own
by `train.py`; the lexicon blend described above is applied when
predicting in the web app and terminal demo, which is what the unseen
50/54 set exercised.

## Features

- Six-class emotion prediction with a full per-class score distribution,
  not just a single label.
- Hybrid lexicon + Naive Bayes scoring with negation handling, as
  described above.
- **Web app** (`app.py` + `templates/index.html`): type a sentence or
  click a sample sentence and see the predicted emotion, score bars for
  all six classes, the words that gave it away, and a negation notice
  when one is detected.
- **Pipeline trace**: the web page's "How it works" section shows each
  preprocessing stage for the submitted text — cleaned text, tokens, and
  tokens after stopword removal.
- **JSON endpoint**: `POST /analyze` accepts `{"text": "..."}` and
  returns the emotion, probability, full distribution, lexicon hits,
  negation flag, and pipeline trace.
- **Terminal demo** (`demo.py`): interactive command-line version with
  example sentences, word clues, and runner-up emotions.
- **Reproducible training and data generation** (`train.py`,
  `gen_data.py`).

## Tech stack

- **Python 3**
- **scikit-learn** — TF-IDF vectorization and Multinomial Naive Bayes
- **pandas** — dataset loading
- **Flask** — web app
- **joblib** — saving/loading the trained model
- Plain HTML/CSS/JavaScript for the single web page (no build step)

## Project structure

```
emotion-detector/
├── app.py                  # Flask web app (routes: / and POST /analyze)
├── demo.py                 # Interactive terminal demo
├── train.py                # Trains the model; prints accuracy,
│                           # classification report, and confusion matrix
├── gen_data.py             # Regenerates data/emotions.csv (fixed seed)
├── requirements.txt        # Python dependencies
├── CONTRIBUTING.md         # Setup and contribution notes
├── data/
│   └── emotions.csv        # 1,560 labelled sentences (260 per emotion)
├── nlp_emo/
│   ├── __init__.py
│   ├── preprocess.py       # Cleaning, tokenization, stopword removal,
│   │                       # pipeline trace
│   ├── lexicon.py          # Emotion lexicon (631 entries, 623 unique
│   │                       # words), phrases, negation handling
│   └── model.py            # TF-IDF + Naive Bayes pipeline and
│                           # hybrid blending logic
└── templates/
    └── index.html          # Web page served by Flask
```

The trained model file (`model.pkl`) is generated by `train.py` and is
not committed to the repository.

## Setup and usage

Requires Python 3. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train the model first — this prints the evaluation results and creates
`model.pkl`, which the app and demo load:

```bash
python3 train.py
```

Then start the web app:

```bash
python3 app.py
```

Open <http://127.0.0.1:5000> in your browser.

Or use the terminal demo instead:

```bash
python3 demo.py
```

## Limitations

- **Sarcasm and irony** are not detected: "oh great, another boring
  lecture" reads as joy.
- **One label per input**: mixed emotions are reduced to a single
  winning class, although the full score distribution is shown.
- **Small, partly template-generated dataset**: performance on
  out-of-domain text (slang, other dialects, long documents) will be
  lower than the measured figures above.
- **English only**, and preprocessing keeps only letters, so emojis and
  punctuation emphasis are ignored.
- The lexicon is hand-built, so coverage and weights reflect the
  authors' judgement rather than a validated resource.

## Project status

Complete as an NLP mini project and kept as a portfolio piece. There is
no automated test suite or CI yet; verification is the `train.py`
evaluation report, the unseen-sentence check described above, and manual
testing through the web app and terminal demo. Sensible next steps, in
rough order: automated tests for preprocessing and negation handling,
evaluating the full hybrid (not just the Naive Bayes pipeline) on a
larger set of real-world sentences, and caching the trained model in
memory instead of reloading it on each prediction.

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Team

NLP mini project by a four-person team:

- Mayank
- Shivam Pandey
- Nitin Pal
- Piyush Singh

## License

Released under the [MIT License](LICENSE).
