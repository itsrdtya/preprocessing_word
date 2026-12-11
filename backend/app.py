from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from preprocessing import preprocess_text, detect_abusive_terms
from model import HateSenseModel

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
app = Flask(__name__, template_folder=str(FRONTEND), static_folder=str(FRONTEND), static_url_path="/static")
CORS(app, resources={r"/*": {"origins": ["http://127.0.0.1:5000", "http://localhost:5000"]}})
model = HateSenseModel()
LABELS = {
    "NON_HS_NON_ABUSIVE": "Non-Hate Speech",
    "HS": "Hate Speech",
    "ABUSIVE": "Abusive Non-Hate Speech",
    "HS_AND_ABUSIVE": "Abusive Hate Speech",
}

@app.get("/")
def home():
    from flask import render_template
    return render_template("index.html")

@app.get("/health")
def health():
    try:
        info = model.info
        return jsonify({"status":"ok", "application":"HateSense", **info})
    except Exception as exc:
        return jsonify({"status":"model_not_ready", "message":str(exc)}), 503

@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error":"Masukkan teks yang valid."}), 400
    if len(text) > 5000:
        return jsonify({"error":"Teks maksimal 5.000 karakter."}), 400
    try:
        clean_text = preprocess_text(text)
        if not clean_text:
            return jsonify({"error":"Teks tidak memiliki kata yang dapat dianalisis."}), 400
        prediction = model.predict(clean_text, text)
        abusive_terms = detect_abusive_terms(text)
        return jsonify({
            "success": True,
            "original_text": text,
            "clean_text": clean_text,
            "prediction": prediction,
            "model_prediction": prediction,
            "category": LABELS.get(prediction, prediction),
            "contains_abusive_terms": bool(abusive_terms),
            "detected_abusive_terms": abusive_terms,
            "model_info": model.info
        })
    except FileNotFoundError as exc:
        return jsonify({"error":str(exc)}), 503
    except Exception:
        app.logger.exception("Gagal memproses prediksi")
        return jsonify({"error":"Terjadi kesalahan saat memproses teks."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
