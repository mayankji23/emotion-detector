# word list for emotion detection: word -> {emotion: weight}
# this is the "human knowledge" half of the project - the trained model
# only knows words from training data, this list covers everyday words.
# weight 3 = strong signal (furious -> anger), 2 = clear link,
# 1 = weak / depends on context.

# word -> {emotion: weight}
LEXICON = {
    # ---------------- JOY ----------------
    "happy": {"joy": 3}, "happiness": {"joy": 3}, "happiest": {"joy": 3},
    "delighted": {"joy": 2}, "thrilled": {"joy": 2}, "excited": {"joy": 2},
    "cheerful": {"joy": 2}, "joyful": {"joy": 3}, "ecstatic": {"joy": 2},
    "overjoyed": {"joy": 3}, "glad": {"joy": 2}, "elated": {"joy": 2},
    "jubilant": {"joy": 2}, "blissful": {"joy": 2}, "merry": {"joy": 2},
    "upbeat": {"joy": 2}, "euphoric": {"joy": 2}, "exuberant": {"joy": 2},
    "wonderful": {"joy": 2}, "fantastic": {"joy": 2}, "awesome": {"joy": 2},
    "fabulous": {"joy": 2}, "splendid": {"joy": 2}, "radiant": {"joy": 2},
    "marvellous": {"joy": 2}, "marvelous": {"joy": 2}, "superb": {"joy": 2},
    "brilliant": {"joy": 2}, "phenomenal": {"joy": 2}, "spectacular": {"joy": 2},
    "celebrate": {"joy": 2}, "celebration": {"joy": 2}, "celebrating": {"joy": 2},
    "party": {"joy": 1}, "festival": {"joy": 1}, "diwali": {"joy": 2},
    "holi": {"joy": 2}, "vacation": {"joy": 1}, "holiday": {"joy": 1},
    "picnic": {"joy": 1}, "trip": {"joy": 1},
    "won": {"joy": 2}, "win": {"joy": 2}, "winning": {"joy": 2},
    "victory": {"joy": 2}, "victorious": {"joy": 2}, "champion": {"joy": 2},
    "trophy": {"joy": 2}, "prize": {"joy": 2}, "medal": {"joy": 2},
    "success": {"joy": 2}, "successful": {"joy": 2}, "achievement": {"joy": 2},
    "accomplished": {"joy": 2}, "proud": {"joy": 2},
    "promoted": {"joy": 2}, "promotion": {"joy": 2}, "graduated": {"joy": 2},
    "graduation": {"joy": 2}, "scholarship": {"joy": 2}, "topped": {"joy": 2},
    "selected": {"joy": 1}, "cleared": {"joy": 1}, "passed": {"joy": 1},
    "bonus": {"joy": 1}, "gift": {"joy": 1}, "gifts": {"joy": 1},
    "laugh": {"joy": 2}, "laughed": {"joy": 2}, "laughing": {"joy": 2},
    "laughter": {"joy": 2}, "giggle": {"joy": 2}, "giggling": {"joy": 2},
    "smile": {"joy": 1}, "smiled": {"joy": 1}, "smiling": {"joy": 1},
    "grinning": {"joy": 1}, "beaming": {"joy": 1},
    "blessed": {"joy": 1}, "lucky": {"joy": 1}, "fortunate": {"joy": 1},
    "grateful": {"joy": 1}, "thankful": {"joy": 1},
    "fun": {"joy": 1}, "enjoy": {"joy": 1}, "enjoyed": {"joy": 1},
    "enjoying": {"joy": 1}, "playful": {"joy": 1},
    "delicious": {"joy": 1}, "tasty": {"joy": 1}, "yummy": {"joy": 1},
    "bite": {"joy": 1}, "savor": {"joy": 1},
    "sunshine": {"joy": 1}, "sunny": {"joy": 1}, "rainbow": {"joy": 1},
    "dance": {"joy": 1}, "dancing": {"joy": 1}, "sing": {"joy": 1},
    "singing": {"joy": 1}, "music": {"joy": 1}, "song": {"joy": 1},
    "dreams": {"joy": 1}, "dream": {"joy": 1},
    "relieved": {"joy": 1}, "relief": {"joy": 1},
    "finally": {"joy": 1}, "friday": {"joy": 1},
    "glows": {"joy": 1}, "glowing": {"joy": 1}, "sparkle": {"joy": 1},
    "breeze": {"joy": 1}, "bliss": {"joy": 2},
    "congratulations": {"joy": 2}, "congrats": {"joy": 2},
    "applause": {"joy": 1}, "cheers": {"joy": 1}, "hurray": {"joy": 2},
    "yay": {"joy": 2}, "yahoo": {"joy": 2},
    "easier": {"joy": 2}, "easy": {"joy": 1}, "beautiful": {"joy": 1},
    "beach": {"joy": 1}, "jokes": {"joy": 2}, "joke": {"joy": 2},
    "friends": {"joy": 1}, "friend": {"joy": 1},
    # ---------------- ANGER ----------------
    "angry": {"anger": 3}, "furious": {"anger": 3}, "irritated": {"anger": 2},
    "annoyed": {"anger": 2}, "annoying": {"anger": 2}, "livid": {"anger": 3},
    "outraged": {"anger": 3}, "outrageous": {"anger": 2},
    "frustrated": {"anger": 2}, "frustrating": {"anger": 2},
    "infuriated": {"anger": 3}, "enraged": {"anger": 3},
    "resentful": {"anger": 2}, "bitter": {"anger": 2}, "hostile": {"anger": 2},
    "agitated": {"anger": 2}, "provoked": {"anger": 2}, "seething": {"anger": 3},
    "exasperated": {"anger": 2}, "incensed": {"anger": 3}, "irate": {"anger": 3},
    "fuming": {"anger": 3}, "disgusted": {"anger": 2}, "offended": {"anger": 2},
    "wrathful": {"anger": 3}, "mad": {"anger": 2}, "rage": {"anger": 3},
    "raging": {"anger": 3}, "temper": {"anger": 2},
    "hate": {"anger": 3}, "hated": {"anger": 3}, "hateful": {"anger": 3},
    "hating": {"anger": 3}, "despise": {"anger": 2}, "loathe": {"anger": 2},
    "shout": {"anger": 2}, "shouted": {"anger": 2}, "shouting": {"anger": 2},
    "yell": {"anger": 2}, "yelled": {"anger": 2}, "yelling": {"anger": 2},
    "scream": {"anger": 1}, "screamed": {"anger": 1}, "screaming": {"anger": 1},
    "argue": {"anger": 2}, "argued": {"anger": 2}, "arguing": {"anger": 2},
    "argument": {"anger": 2}, "fight": {"anger": 1}, "fighting": {"anger": 1},
    "quarrel": {"anger": 2}, "clash": {"anger": 1},
    "lie": {"anger": 2}, "lied": {"anger": 2}, "lying": {"anger": 2},
    "lies": {"anger": 2}, "liar": {"anger": 2}, "cheat": {"anger": 2},
    "cheated": {"anger": 2}, "cheating": {"anger": 2},
    "steal": {"anger": 2}, "stole": {"anger": 2}, "stolen": {"anger": 2},
    "stealing": {"anger": 2}, "robbed": {"anger": 2}, "robbery": {"anger": 2},
    "betray": {"anger": 2}, "betrayed": {"anger": 3}, "betrayal": {"anger": 3},
    "insult": {"anger": 2}, "insulted": {"anger": 2}, "mock": {"anger": 2},
    "mocked": {"anger": 2}, "mocking": {"anger": 2}, "taunt": {"anger": 2},
    "ridicule": {"anger": 2}, "humiliate": {"anger": 2},
    "blame": {"anger": 1}, "blamed": {"anger": 2}, "blaming": {"anger": 1},
    "accuse": {"anger": 1}, "accused": {"anger": 1},
    "rude": {"anger": 2}, "rudely": {"anger": 2}, "arrogant": {"anger": 2},
    "selfish": {"anger": 1}, "stubborn": {"anger": 1},
    "unfair": {"anger": 2}, "injustice": {"anger": 2}, "biased": {"anger": 1},
    "fair": {"joy": 1},
    "scold": {"anger": 2}, "scolded": {"anger": 2}, "scolding": {"anger": 2},
    "punish": {"anger": 1}, "punished": {"anger": 1},
    "traffic": {"anger": 1}, "jam": {"anger": 1}, "delayed": {"anger": 1},
    "delay": {"anger": 1}, "late": {"anger": 1}, "cancelled": {"anger": 1},
    "overcharged": {"anger": 2}, "overcharge": {"anger": 2},
    "charged": {"anger": 2}, "refund": {"anger": 1}, "complaint": {"anger": 1},
    "complain": {"anger": 1}, "complained": {"anger": 1},
    "broken": {"anger": 1}, "spoiled": {"anger": 1}, "ruined": {"anger": 1},
    "waste": {"anger": 1}, "wasted": {"anger": 1}, "useless": {"anger": 1},
    "idiot": {"anger": 2}, "stupid": {"anger": 2}, "dumb": {"anger": 1},
    "nonsense": {"anger": 1}, "rubbish": {"anger": 1},
    "damn": {"anger": 1}, "hell": {"anger": 1},
    "wrong": {"anger": 1}, "mistake": {"anger": 1},
    "lose": {"anger": 1}, "losing": {"anger": 1},
    "cannot": {"fear": 1}, "tolerate": {"anger": 1},
    "slammed": {"anger": 1}, "smashed": {"anger": 1}, "kicked": {"anger": 1},
    "spilled": {"anger": 1}, "garbage": {"anger": 1},
    "refused": {"anger": 2}, "denied": {"anger": 1},
    # ---------------- SADNESS ----------------
    "sad": {"sadness": 3}, "sadness": {"sadness": 3}, "saddest": {"sadness": 3},
    "unhappy": {"sadness": 2}, "miserable": {"sadness": 3},
    "gloomy": {"sadness": 2}, "depressed": {"sadness": 3},
    "depressing": {"sadness": 2}, "depression": {"sadness": 3},
    "dejected": {"sadness": 2}, "disheartened": {"sadness": 2},
    "dismal": {"sadness": 2}, "downcast": {"sadness": 2},
    "heartbroken": {"sadness": 3}, "brokenhearted": {"sadness": 3},
    "sorrow": {"sadness": 3}, "sorrowful": {"sadness": 3},
    "grief": {"sadness": 3}, "grieving": {"sadness": 3}, "mourn": {"sadness": 2},
    "mourning": {"sadness": 2}, "bereaved": {"sadness": 2},
    "lonely": {"sadness": 2}, "loneliness": {"sadness": 2}, "alone": {"sadness": 1},
    "isolated": {"sadness": 1}, "abandoned": {"sadness": 2},
    "cry": {"sadness": 3}, "cried": {"sadness": 3}, "crying": {"sadness": 3},
    "weep": {"sadness": 3}, "wept": {"sadness": 3}, "weeping": {"sadness": 3},
    "sob": {"sadness": 3}, "sobbed": {"sadness": 3}, "sobbing": {"sadness": 3},
    "tears": {"sadness": 2}, "tearful": {"sadness": 2}, "teary": {"sadness": 2},
    "weepy": {"sadness": 2},
    "died": {"sadness": 3}, "die": {"sadness": 2}, "dying": {"sadness": 2},
    "death": {"sadness": 3}, "dead": {"sadness": 2},
    "passed": {"sadness": 2}, "funeral": {"sadness": 2},
    "lost": {"sadness": 2}, "loss": {"sadness": 2}, "lose": {"sadness": 1},
    "losing": {"sadness": 1}, "miss": {"sadness": 1}, "missed": {"sadness": 1},
    "missing": {"sadness": 1}, "misses": {"sadness": 1},
    "goodbye": {"sadness": 2}, "farewell": {"sadness": 2}, "parting": {"sadness": 1},
    "failed": {"sadness": 2}, "fail": {"sadness": 1}, "failure": {"sadness": 2},
    "failing": {"sadness": 1}, "flunked": {"sadness": 2},
    "rejected": {"sadness": 2}, "rejection": {"sadness": 2},
    "disappointed": {"sadness": 2}, "disappointing": {"sadness": 1},
    "despair": {"sadness": 3}, "despairing": {"sadness": 3},
    "hopeless": {"sadness": 3}, "hopelessness": {"sadness": 3},
    "helpless": {"sadness": 2}, "worthless": {"sadness": 2},
    "regret": {"sadness": 2}, "regretted": {"sadness": 2}, "regretful": {"sadness": 2},
    "guilt": {"sadness": 1}, "guilty": {"sadness": 1}, "ashamed": {"sadness": 1},
    "empty": {"sadness": 1}, "emptiness": {"sadness": 2}, "hollow": {"sadness": 1},
    "silent": {"sadness": 1}, "silence": {"sadness": 1},
    "blue": {"sadness": 1}, "grey": {"sadness": 1}, "gray": {"sadness": 1},
    "dull": {"sadness": 1}, "gloomy": {"sadness": 2},
    "terrible": {"sadness": 1}, "awful": {"sadness": 1}, "horrible": {"sadness": 1},
    "pain": {"sadness": 1}, "painful": {"sadness": 1}, "hurt": {"sadness": 1},
    "hurts": {"sadness": 1}, "hurting": {"sadness": 1}, "ache": {"sadness": 1},
    "suffer": {"sadness": 1}, "suffering": {"sadness": 1}, "suffered": {"sadness": 1},
    "poor": {"sadness": 1}, "unfortunate": {"sadness": 1},
    "divorce": {"sadness": 2}, "broke": {"sadness": 1},
    "withered": {"sadness": 1}, "faded": {"sadness": 1},
    "forgotten": {"sadness": 1}, "ignored": {"sadness": 1},
    # ---------------- FEAR ----------------
    "afraid": {"fear": 3}, "scared": {"fear": 3}, "frightened": {"fear": 3},
    "terrified": {"fear": 3}, "terrifying": {"fear": 3}, "terror": {"fear": 3},
    "fearful": {"fear": 3}, "fear": {"fear": 2},
    "anxious": {"fear": 2}, "anxiety": {"fear": 2},
    "nervous": {"fear": 2}, "nervousness": {"fear": 2},
    "worried": {"fear": 2}, "worry": {"fear": 2}, "worrying": {"fear": 2},
    "worries": {"fear": 2},
    "panic": {"fear": 3}, "panicked": {"fear": 3}, "panicking": {"fear": 3},
    "dread": {"fear": 2}, "dreaded": {"fear": 2}, "dreading": {"fear": 2},
    "horror": {"fear": 3}, "horrified": {"fear": 3}, "horrifying": {"fear": 3},
    "alarm": {"fear": 1}, "alarmed": {"fear": 2}, "alarming": {"fear": 2},
    "uneasy": {"fear": 2}, "restless": {"fear": 1}, "tense": {"fear": 1},
    "tension": {"fear": 1}, "trembling": {"fear": 2}, "tremble": {"fear": 2},
    "shaky": {"fear": 1}, "shaking": {"fear": 1}, "shiver": {"fear": 1},
    "shivering": {"fear": 1}, "sweat": {"fear": 1}, "sweating": {"fear": 1},
    "petrified": {"fear": 3}, "paralyzed": {"fear": 2},
    "spooked": {"fear": 2}, "spooky": {"fear": 2}, "freaked": {"fear": 2},
    "creepy": {"fear": 2}, "eerie": {"fear": 2}, "eery": {"fear": 2},
    "haunted": {"fear": 2}, "ghost": {"fear": 2}, "ghosts": {"fear": 2},
    "nightmare": {"fear": 2}, "nightmares": {"fear": 2},
    "scary": {"fear": 2}, "scare": {"fear": 2}, "scares": {"fear": 2},
    "danger": {"fear": 2}, "dangerous": {"fear": 2}, "endangered": {"fear": 2},
    "threat": {"fear": 2}, "threatened": {"fear": 2}, "threatening": {"fear": 2},
    "risk": {"fear": 1}, "risky": {"fear": 1},
    "dark": {"fear": 1}, "darkness": {"fear": 1},
    "shadow": {"fear": 1}, "shadows": {"fear": 1},
    "midnight": {"fear": 1}, "alone": {"fear": 1},
    "stranger": {"fear": 2}, "strangers": {"fear": 2},
    "masked": {"fear": 3}, "suspicious": {"fear": 1},
    "snake": {"fear": 2}, "snakes": {"fear": 2}, "spider": {"fear": 1},
    "storm": {"fear": 1}, "thunderstorm": {"fear": 1}, "thunder": {"fear": 1},
    "earthquake": {"fear": 2}, "flood": {"fear": 1}, "fire": {"fear": 1},
    "accident": {"fear": 1}, "crash": {"fear": 1}, "skidded": {"fear": 2},
    "turbulence": {"fear": 2}, "stuck": {"fear": 1},
    "heights": {"fear": 1}, "deep": {"fear": 1},
    "blood": {"fear": 1}, "injection": {"fear": 1}, "needle": {"fear": 1},
    "operation": {"fear": 1}, "surgery": {"fear": 1}, "hospital": {"fear": 1},
    "report": {"fear": 1}, "results": {"fear": 1}, "scan": {"fear": 1},
    "exam": {"fear": 1}, "interview": {"fear": 1}, "deadline": {"fear": 1},
    "jittery": {"fear": 1}, "timid": {"fear": 1}, "apprehensive": {"fear": 2},
    "startled": {"fear": 1}, "faint": {"fear": 1},
    "elevator": {"fear": 1}, "dropped": {"fear": 1},
    "breathing": {"fear": 2}, "footsteps": {"fear": 1}, "knock": {"fear": 1},
    "scream": {"fear": 1},
    # ---------------- SURPRISE ----------------
    "surprised": {"surprise": 3}, "surprise": {"surprise": 3},
    "surprising": {"surprise": 2}, "amazed": {"surprise": 2},
    "amazement": {"surprise": 2}, "astonished": {"surprise": 3},
    "astonishing": {"surprise": 2}, "astounded": {"surprise": 3},
    "astounding": {"surprise": 2}, "stunned": {"surprise": 3},
    "stunning": {"surprise": 2}, "shocked": {"surprise": 3},
    "shock": {"surprise": 2}, "shocking": {"surprise": 2},
    "startled": {"surprise": 2}, "startling": {"surprise": 2},
    "bewildered": {"surprise": 2}, "dumbfounded": {"surprise": 3},
    "flabbergasted": {"surprise": 3}, "speechless": {"surprise": 2},
    "thunderstruck": {"surprise": 3}, "dazed": {"surprise": 1},
    "wow": {"surprise": 3}, "whoa": {"surprise": 2},
    "unbelievable": {"surprise": 3}, "incredible": {"surprise": 2},
    "unexpected": {"surprise": 3}, "unexpectedly": {"surprise": 3},
    "unforeseen": {"surprise": 2}, "sudden": {"surprise": 2},
    "suddenly": {"surprise": 2}, "abrupt": {"surprise": 1},
    "abruptly": {"surprise": 1},
    "miracle": {"surprise": 2}, "miraculous": {"surprise": 2},
    "coincidence": {"surprise": 1}, "twist": {"surprise": 2},
    "gasp": {"surprise": 1}, "gasped": {"surprise": 1},
    "discovered": {"surprise": 1}, "discovery": {"surprise": 1},
    "revealed": {"surprise": 1}, "reveal": {"surprise": 1},
    "announced": {"surprise": 1}, "announcement": {"surprise": 1},
    "appeared": {"surprise": 1}, "emerged": {"surprise": 1},
    "popped": {"surprise": 1}, "instantly": {"surprise": 2},
    "lottery": {"surprise": 2}, "magician": {"surprise": 2},
    # ---------------- LOVE ----------------
    "love": {"love": 3}, "loved": {"love": 3}, "loving": {"love": 3},
    "lovely": {"love": 2}, "loveliest": {"love": 2},
    "adore": {"love": 2}, "adored": {"love": 2}, "adorable": {"love": 2},
    "affection": {"love": 2}, "affectionate": {"love": 2},
    "fond": {"love": 2}, "fondness": {"love": 2},
    "cherish": {"love": 2}, "cherished": {"love": 2}, "cherishing": {"love": 2},
    "treasure": {"love": 2}, "treasured": {"love": 2},
    "devoted": {"love": 2}, "devotion": {"love": 2},
    "tender": {"love": 2}, "tenderness": {"love": 2},
    "caring": {"love": 2}, "care": {"love": 1}, "cares": {"love": 1},
    "romantic": {"love": 2}, "romance": {"love": 2},
    "passionate": {"love": 2}, "passion": {"love": 1},
    "smitten": {"love": 2}, "enamored": {"love": 2}, "infatuated": {"love": 2},
    "doting": {"love": 2}, "warmhearted": {"love": 2},
    "sweetheart": {"love": 3}, "darling": {"love": 3}, "beloved": {"love": 3},
    "dearest": {"love": 2}, "sweetest": {"love": 2},
    "hug": {"love": 2}, "hugs": {"love": 2}, "hugged": {"love": 2},
    "hugging": {"love": 2}, "embrace": {"love": 2}, "embraced": {"love": 2},
    "kiss": {"love": 2}, "kissed": {"love": 2}, "kisses": {"love": 2},
    "cuddle": {"love": 2}, "cuddling": {"love": 2},
    "heart": {"love": 1}, "hearts": {"love": 1}, "heartbeat": {"love": 1},
    "melt": {"love": 1}, "melted": {"love": 2}, "melting": {"love": 1},
    "marry": {"love": 2}, "married": {"love": 2}, "marriage": {"love": 2},
    "wedding": {"love": 2}, "engaged": {"love": 3}, "engagement": {"love": 2},
    "proposal": {"love": 2}, "proposed": {"love": 2},
    "anniversary": {"love": 2}, "valentine": {"love": 2}, "date": {"love": 1},
    "together": {"love": 1}, "forever": {"love": 1},
    "family": {"love": 1}, "mother": {"love": 1}, "father": {"love": 1},
    "parents": {"love": 1}, "grandmother": {"love": 1}, "grandfather": {"love": 1},
    "baby": {"love": 1}, "child": {"love": 1},
    "kind": {"love": 1}, "kindness": {"love": 1}, "kindhearted": {"love": 1},
    "gentle": {"love": 1}, "gently": {"love": 1}, "compassion": {"love": 1},
    "warm": {"love": 1}, "warmth": {"love": 1},
    "missed": {"love": 1},
    "home": {"love": 1},
    "story": {"love": 1}, "stories": {"love": 1},
    "knitted": {"love": 1}, "sweater": {"love": 1}, "orphanage": {"love": 1},
    "flowers": {"love": 1}, "letter": {"love": 1}, "letters": {"love": 1},
    "sunset": {"love": 1},
}

# Multi-word phrases: matched on the token stream before single words.
# Phrase hits consume their tokens so component words are not double-counted.
PHRASES = {
    ("out", "of", "the", "blue"): {"surprise": 3},
    ("passed", "away"): {"sadness": 3},
    ("lose", "my", "mind"): {"anger": 2},
    ("losing", "my", "mind"): {"anger": 2},
    ("strange", "noise"): {"fear": 2},
    ("ran", "away"): {"sadness": 2},
    ("stopped", "talking"): {"sadness": 2},
    ("first", "time"): {"surprise": 1},
    ("dreams", "come", "true"): {"joy": 2},
    ("dream", "come", "true"): {"joy": 2},
    ("did", "not", "see"): {"surprise": 1},
}

# Negation words: a lexicon hit right after one of these is ignored
# ("I am not happy" should not score joy). "t" covers can't/don't/won't,
# which the cleaner splits into e.g. ["can", "t"].
NEGATIONS = {"not", "never", "no", "n't", "cannot", "cant", "dont",
             "doesnt", "didnt", "wont", "isnt", "arent", "wasnt", "t"}

# Strong negations that FLIP an emotion word's vote: "not happy" -> sadness,
# "not sad" -> joy (relief), "not afraid" -> joy. "cannot"/"can't" are
# excluded: "I cannot tolerate this" is anger, not joy.
FLIP_NEGATIONS = {"not", "never", "no", "neither", "nor"}
FLIP = {"joy": "sadness", "love": "sadness", "sadness": "joy",
        "anger": "joy", "fear": "joy", "surprise": None}


def _phrase_spans(tokens):
    """Find non-overlapping phrase matches. Returns {start_idx: (length, emo_weights)}."""
    spans = {}
    i = 0
    while i < len(tokens):
        best = None
        for phrase, weights in PHRASES.items():
            L = len(phrase)
            if tuple(tokens[i:i + L]) == phrase:
                if best is None or L > best[0]:
                    best = (L, weights)
        if best:
            spans[i] = best
            i += best[0]
        else:
            i += 1
    return spans


def lexicon_scores(tokens):
    # score the words against the list above.
    # returns: scores per emotion, which words matched, whether "not"/"never"
    # was found, and the flipped weight ("not happy" counts as sadness).
    # words after "not"/"never"/"no" are skipped, phrases win over single words.
    scores = {"joy": 0.0, "anger": 0.0, "sadness": 0.0,
              "fear": 0.0, "surprise": 0.0, "love": 0.0}
    hits = []
    negated = False
    flipped = 0.0
    spans = _phrase_spans(tokens)
    consumed = set()
    for start, (length, weights) in spans.items():
        for emo, w in weights.items():
            scores[emo] += w
        hits.append(" ".join(tokens[start:start + length]))
        consumed.update(range(start, start + length))
    for i, tok in enumerate(tokens):
        if i in consumed:
            continue
        entry = LEXICON.get(tok)
        if not entry:
            continue
        # Negation within the previous 2 tokens ("not very happy",
        # "do not feel cheerful"): skip the word, and for strong negations
        # flip its vote to the opposite emotion.
        neg_by = next((tokens[j] for j in range(max(0, i - 2), i)
                       if tokens[j] in NEGATIONS), None)
        if neg_by is not None:
            negated = True
            if neg_by in FLIP_NEGATIONS:
                for emo, w in entry.items():
                    flipped_emo = FLIP.get(emo)
                    if flipped_emo:
                        scores[flipped_emo] += w
                        flipped += w
                hits.append("not " + tok)
            continue  # negated: "not happy" must not count as joy
        for emo, w in entry.items():
            scores[emo] += w
        hits.append(tok)
    return scores, hits, negated, flipped
