# text cleaning for the emotion detector
# steps: clean -> split into words -> remove stopwords

import re

# words like "the", "is", "and" don't tell us any emotion, so we drop them.
# (negation like "not happy" is handled separately by the word list,
#  which looks at the raw words before stopwords are removed)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "that'll", "these", "those", "am",
    "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "a", "an", "the",
    "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
TOKEN_RE = re.compile(r"[a-z]+")


def clean_text(text):
    # lowercase, remove links/html, keep only letters
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    # split into words
    return TOKEN_RE.findall(text)


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS]


def preprocess(text):
    # full pipeline -> one clean string for the vectorizer
    return " ".join(remove_stopwords(tokenize(clean_text(text))))


def pipeline_trace(text):
    # shows every step separately, the web page uses this for the demo
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    filtered = remove_stopwords(tokens)
    return {
        "original": text,
        "cleaned": cleaned,
        "tokens": tokens,
        "after_stopwords": filtered,
        "final": " ".join(filtered),
    }
