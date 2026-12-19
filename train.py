
from nlp_emo.model import train, CLASSES

if __name__ == "__main__":
    print("Training emotion classifier (6 classes)...\n")
    results = train()

    print(f"Train samples : {results['train_size']}")
    print(f"Test samples  : {results['test_size']}")
    print(f"Accuracy      : {results['accuracy']:.2%}\n")

    print("Classification report:")
    print(results["report"])

    print("Confusion matrix [rows = actual, cols = predicted]")
    print("            " + "  ".join(f"{c[:6]:>6}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        row = "  ".join(f"{v:>6}" for v in results["confusion_matrix"][i])
        print(f"  {c[:10]:<10}{row}")

    print(f"\nModel saved to: {results['model_path']}")
