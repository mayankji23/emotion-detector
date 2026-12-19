
from flask import Flask, jsonify, render_template, request

from nlp_emo.model import predict
from nlp_emo.preprocess import pipeline_trace

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    r = predict([text])[0]
    return jsonify({
        "emotion": r["emotion"],
        "probability": r["probability"],
        "distribution": r["distribution"],
        "lexicon_hits": r["lexicon_hits"],
        "negation_detected": r["negation_detected"],
        "trace": pipeline_trace(text),
    })


if __name__ == "__main__":
    print("Open in browser: http://127.0.0.1:5000")
    app.run(debug=False)
