from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import os

from preprocessing_hatesense_abusive import preprocessing, detect_abusive_terms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

app = Flask(
    __name__,
    template_folder=FRONTEND_DIR,
    static_folder=FRONTEND_DIR,
    static_url_path="/static"
)
CORS(app)

# Semua artefak model akan diletakkan langsung di folder backend.
MODEL_PATH = os.path.join(BASE_DIR, "best_model_hatesense.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "feature_extractor_hatesense.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "hatesense_metadata.pkl")


def load_artifact(path, description):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{description} tidak ditemukan: {path}. "
            "Pastikan file hasil training sudah dipindahkan ke folder backend."
        )
    return joblib.load(path)


model = load_artifact(MODEL_PATH, "Model klasifikasi")
feature_extractor = load_artifact(FEATURE_PATH, "Feature extractor")
metadata = load_artifact(METADATA_PATH, "Metadata model")

BEST_FEATURE = metadata.get("best_feature")
BEST_MODEL = metadata.get("best_model")

SUPPORTED_FEATURES = {"TF-IDF", "Bag of Words", "One-Hot", "FastText", "Word2Vec"}
if BEST_FEATURE not in SUPPORTED_FEATURES:
    raise ValueError(
        f"Metode fitur pada metadata tidak dikenali: {BEST_FEATURE}. "
        f"Metode yang didukung: {sorted(SUPPORTED_FEATURES)}"
    )

LABELS = {
    "NON_HS_NON_ABUSIVE": "Non-Hate Speech",
    "HS": "Hate Speech",
    "ABUSIVE": "Abusive Non-Hate Speech",
    "HS_AND_ABUSIVE": "Abusive Hate Speech"
}


def embedding_vector(text, embedding_model):
    """Mengubah teks menjadi rata-rata embedding untuk FastText/Word2Vec."""
    tokens = text.split()
    keyed_vectors = embedding_model.wv
    vector_size = keyed_vectors.vector_size

    vectors = []
    for token in tokens:
        try:
            vectors.append(keyed_vectors[token])
        except (KeyError, TypeError):
            continue

    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)


def transform_text(clean_text):
    """Menerapkan feature extractor yang dipilih saat training."""
    if BEST_FEATURE in {"TF-IDF", "Bag of Words", "One-Hot"}:
        return feature_extractor.transform([clean_text])

    if BEST_FEATURE in {"FastText", "Word2Vec"}:
        vector = embedding_vector(clean_text, feature_extractor)
        return vector.reshape(1, -1)

    raise ValueError(f"Metode fitur belum didukung: {BEST_FEATURE}")


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "application": "HateSense",
        "feature_extraction": BEST_FEATURE,
        "model": BEST_MODEL
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not data or "text" not in data:
            return jsonify({"error": "Input teks tidak ditemukan"}), 400

        original_text = data["text"]
        if not isinstance(original_text, str) or not original_text.strip():
            return jsonify({"error": "Teks tidak boleh kosong"}), 400

        # 1. Preprocessing teks dengan aturan yang sama seperti saat training.
        clean_text = preprocessing(original_text)
        if not clean_text.strip():
            return jsonify({"error": "Teks tidak dapat diproses"}), 400

        # 2. Deteksi kosakata abusive menggunakan abusive_hatesense_139.csv.
        #    Fungsi ini hanya mendeteksi dan melaporkan kata, tidak menghapus teks
        #    atau mengganti hasil prediksi model.
        detected_abusive_terms = detect_abusive_terms(original_text)

        # 3. Klasifikasi tetap dilakukan oleh model Machine Learning.
        text_vector = transform_text(clean_text)
        model_prediction = str(model.predict(text_vector)[0])

        # Gabungkan dua informasi: model menentukan unsur hate speech,
        # sedangkan kamus menentukan ada/tidaknya kosakata abusive.
        model_is_hate = model_prediction in {"HS", "HS_AND_ABUSIVE"}
        model_is_abusive = model_prediction in {"ABUSIVE", "HS_AND_ABUSIVE"}
        has_abusive_terms = bool(detected_abusive_terms)

        if model_is_hate and (model_is_abusive or has_abusive_terms):
            prediction = "HS_AND_ABUSIVE"
        elif model_is_hate:
            prediction = "HS"
        elif model_is_abusive or has_abusive_terms:
            prediction = "ABUSIVE"
        else:
            prediction = "NON_HS_NON_ABUSIVE"

        category = LABELS.get(prediction, prediction)

        response = {
            "original_text": original_text,
            "clean_text": clean_text,
            "prediction": prediction,
            "model_prediction": model_prediction,
            "category": category,
            "feature_extraction": BEST_FEATURE,
            "model": BEST_MODEL,
            "contains_abusive_terms": has_abusive_terms,
            "detected_abusive_terms": detected_abusive_terms
        }

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(text_vector)[0]
            classes = getattr(model, "classes_", [])
            response["probabilities"] = {
                LABELS.get(str(label), str(label)): float(probability)
                for label, probability in zip(classes, probabilities)
            }

        return jsonify(response)

    except Exception as error:
        app.logger.exception("Kesalahan saat melakukan prediksi")
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(debug=True)
