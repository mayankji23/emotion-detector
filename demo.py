
from nlp_emo.model import predict

EMOJI = {"joy": "😄", "anger": "😠", "sadness": "😢",
         "fear": "😨", "surprise": "😲", "love": "❤️"}

EXAMPLES = [
    "I just got the internship, I am overjoyed and thrilled!",
    "The train was cancelled again, I am furious about this.",
    "Sitting alone tonight feeling lonely and miserable.",
]

print("=" * 62)
print("  EMOTION DETECTOR - interactive demo")
print("  Type a sentence and press Enter (or 'q' to quit)")
print("=" * 62)

for ex in EXAMPLES:
    r = predict([ex])[0]
    print(f"\n> {ex}")
    print(f"  -> {EMOJI[r['emotion']]} {r['emotion'].upper()} ({r['probability']:.0%})")

print("\n" + "-" * 62)
while True:
    text = input("\nYour sentence (q to quit): ").strip()
    if text.lower() in {"q", "quit", "exit"} or not text:
        print("Bye!")
        break
    r = predict([text])[0]
    print(f"  -> {EMOJI[r['emotion']]} {r['emotion'].upper()} ({r['probability']:.0%})")
    if r["lexicon_hits"]:
        print(f"     word clues: {', '.join(r['lexicon_hits'][:6])}")
    if r["negation_detected"]:
        print("     (negation detected — negated words were ignored)")
    top3 = sorted(r["distribution"].items(), key=lambda kv: kv[1], reverse=True)[:3]
    print("     runner-ups:", ", ".join(f"{e} {p:.0%}" for e, p in top3[1:]))
