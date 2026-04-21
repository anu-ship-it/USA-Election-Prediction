from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

BASE = os.path.dirname(__file__)
with open(os.path.join(BASE, "model/vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)
with open(os.path.join(BASE, "model/model.pkl"), "rb") as f:
    model = pickle.load(f)

LABEL_MAP = {0: "Democrat", 1: "Republican", 2: "Neutral"}
COLOR_MAP = {0: "#1a6fd4", 1: "#cc2936", 2: "#6b7280"}
ICON_MAP  = {0: "🔵", 1: "🔴", 2: "⚪"}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    vec = vectorizer.transform([text])
    pred = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0].tolist()

    probabilities = {
        "Democrat":   round(probs[0] * 100, 1),
        "Republican": round(probs[1] * 100, 1),
        "Neutral":    round(probs[2] * 100, 1),
    }

    return jsonify({
        "prediction": LABEL_MAP[pred],
        "color":      COLOR_MAP[pred],
        "icon":       ICON_MAP[pred],
        "probabilities": probabilities,
    })

@app.route("/batch", methods=["POST"])
def batch():
    data = request.get_json()
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "No texts provided"}), 400

    results = []
    dem_count = rep_count = neu_count = 0
    for t in texts:
        t = t.strip()
        if not t:
            continue
        vec = vectorizer.transform([t])
        pred = int(model.predict(vec)[0])
        probs = model.predict_proba(vec)[0].tolist()
        label = LABEL_MAP[pred]
        if pred == 0: dem_count += 1
        elif pred == 1: rep_count += 1
        else: neu_count += 1
        results.append({
            "text":       t[:80] + ("..." if len(t) > 80 else ""),
            "prediction": label,
            "color":      COLOR_MAP[pred],
            "icon":       ICON_MAP[pred],
            "dem_prob":   round(probs[0]*100, 1),
            "rep_prob":   round(probs[1]*100, 1),
            "neu_prob":   round(probs[2]*100, 1),
        })

    total = len(results) or 1
    overall = "Democrat" if dem_count >= rep_count and dem_count >= neu_count else \
              "Republican" if rep_count >= neu_count else "Neutral"

    return jsonify({
        "results":   results,
        "summary": {
            "Democrat":   round(dem_count/total*100, 1),
            "Republican": round(rep_count/total*100, 1),
            "Neutral":    round(neu_count/total*100, 1),
            "overall":    overall,
            "total":      total,
        }
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
