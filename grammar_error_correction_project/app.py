from flask import Flask, render_template, request, jsonify
from correction_engine import GrammarCorrectionEngine

app = Flask(__name__)
engine = GrammarCorrectionEngine()

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify({"status": "ok", "engine": engine.engine_name})

@app.post("/correct")
def correct():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide non-empty text."}), 400
    if len(text) > 10000:
        return jsonify({"error": "Text is too long. Maximum length is 10,000 characters."}), 413

    results = engine.correct_text(text)
    return jsonify({
        "original_text": text,
        "engine": engine.engine_name,
        "results": results
    })

if __name__ == "__main__":
    # Debug is disabled by default for safer local execution.
    app.run(host="127.0.0.1", port=5000, debug=False)
