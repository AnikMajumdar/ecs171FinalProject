"""Live demo web app: Naive Bayes vs. Logistic Regression on 20 Newsgroups.

Run from the repo root:
    python app/app.py
then open http://127.0.0.1:5001  (not 5000: macOS AirPlay Receiver occupies it and answers 403)

Requires models/demo_bundle.joblib, produced by notebooks/train_and_export.ipynb.
"""
import random
import sys
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import nbvslr as nv  # noqa: E402

BUNDLE_PATH = ROOT / "models" / "demo_bundle.joblib"
if not BUNDLE_PATH.exists():
    sys.exit(f"Missing {BUNDLE_PATH}. Run notebooks/train_and_export.ipynb first.")
BUNDLE = joblib.load(BUNDLE_PATH)

# Readable held-out posts for the "random test post" button (not empty, not huge).
SAMPLES = {
    pair: [i for i, t in enumerate(p["test_text"]) if 150 <= len(t.strip()) <= 1500]
    for pair, p in BUNDLE["pairs"].items()
}

# Vercel serves public/** from its CDN; locally Flask serves the same folder at /static.
app = Flask(__name__, static_folder=str(ROOT / "public" / "static"))


def config():
    """Everything the page needs up front: tasks, training sizes, learning curves."""
    return {
        pair: {
            "label": p["label"],
            "classes": p["short"],
            "sizes": p["sizes"],
            "p": p["p"],
            "n_train": p["n_train"],
            "n_test": len(p["test_y"]),
            "crossover": p["crossover"],
            "curves": p["curves"],
            "hp": {k: v["params"] for k, v in p["tuned"].items()},
            "showcase_m": p.get("showcase_m"),
            "n_showcase": len(p.get("showcase", [])),
        }
        for pair, p in BUNDLE["pairs"].items()
    }


def _args():
    src = request.get_json(silent=True) or request.args
    pair = src.get("pair", "easy")
    if pair not in BUNDLE["pairs"]:
        raise ValueError(f"unknown pair {pair}")
    sizes = BUNDLE["pairs"][pair]["sizes"]
    m = int(src.get("m", sizes[-1]))
    if m not in sizes:
        m = min(sizes, key=lambda s: abs(s - m))  # snap to the nearest trained size
    return pair, m, src


@app.route("/")
def index():
    return render_template("index.html", config=config(), model_names=BUNDLE["model_names"])


@app.post("/api/predict")
def predict():
    pair, m, src = _args()
    text = (src.get("text") or "").strip()
    if not text:
        return jsonify(error="Type or load some text first."), 400
    return jsonify(pair=pair, m=m, **nv.predict_one(BUNDLE, pair, m, text))


@app.get("/api/random")
def random_post():
    pair, _, src = _args()
    p = BUNDLE["pairs"][pair]
    pool = SAMPLES[pair]
    if src.get("showcase") and p.get("showcase"):
        pool = p["showcase"]  # hand-picked: NB right and LR wrong at showcase_m (see the notebook)
    i = random.choice(pool)
    return jsonify(text=p["test_text"][i].strip(), label=p["short"][p["test_y"][i]], index=i)


@app.get("/api/evaluate")
def evaluate():
    pair, m, _ = _args()
    return jsonify(pair=pair, m=m, results=nv.evaluate(BUNDLE, pair, m))


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify(error=str(e)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
