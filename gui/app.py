import os
import sys

from flask import Flask, jsonify, render_template, request

# Ensure project root is on sys.path so `src.*` imports work regardless of CWD
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import LABEL_COLUMNS, THRESHOLD
from src.inference import load_inference_model, predict_single

app = Flask(__name__)

# Load tokenizer and model once at startup
tokenizer, model = load_inference_model()


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        label_columns=LABEL_COLUMNS,
        default_threshold=f"{THRESHOLD:.2f}",
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Komentar tidak boleh kosong."}), 400

    try:
        threshold = float(data.get("threshold", THRESHOLD))
    except (TypeError, ValueError):
        return jsonify({"error": "Nilai threshold tidak valid."}), 400

    if not 0.0 <= threshold <= 1.0:
        return jsonify({"error": "Threshold harus berada di antara 0.00 dan 1.00."}), 400

    try:
        result = predict_single(
            text=text,
            tokenizer=tokenizer,
            model=model,
            threshold=threshold,
        )
    except Exception as exc:
        return jsonify({"error": f"Terjadi kesalahan saat inferensi: {exc}"}), 500

    return jsonify(
        {
            "text": result["text"],
            "threshold": threshold,
            "labels": LABEL_COLUMNS,
            "probabilities": result["probabilities"],
            "predictions": result["predictions"],
            "predicted_labels": result["predicted_labels"],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
