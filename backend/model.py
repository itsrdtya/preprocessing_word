from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

MODEL_DIR = Path(__file__).resolve().parent / "models"
ARTIFACT_PATH = MODEL_DIR / "hatesense_model.joblib"

class HateSenseModel:
    def __init__(self, artifact_path=ARTIFACT_PATH):
        self.artifact_path = Path(artifact_path)
        self.bundle = None

    def load(self):
        if not self.artifact_path.exists():
            raise FileNotFoundError("Model belum tersedia. Jalankan notebook ML sampai tahap evaluasi dan export model.")
        self.bundle = joblib.load(self.artifact_path)
        required = {"vectorizer", "classifier", "labels", "feature_name", "use_dict"}
        if not required.issubset(self.bundle):
            raise ValueError(f"Artefak model tidak lengkap. Field wajib: {sorted(required)}")
        return self

    def _transform(self, clean_text, original_text=None):
        feature = self.bundle["feature_name"].replace("_plus_dict", "")
        vectorizer = self.bundle["vectorizer"]
        if feature == "tfidf_word_char":
            word_vec, char_vec = vectorizer
            matrix = hstack([word_vec.transform([clean_text]), char_vec.transform([clean_text])]).tocsr()
        elif feature in {"fasttext", "word2vec"}:
            model = vectorizer
            tokens = clean_text.split()
            vectors = [model.wv[t] for t in tokens if t in model.wv]
            vector = np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)
            matrix = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        else:
            matrix = vectorizer.transform([clean_text])
        if self.bundle["use_dict"]:
            from preprocessing import detect_abusive_terms
            has_term = bool(detect_abusive_terms(original_text or clean_text))
            matrix = hstack([matrix, csr_matrix([[int(has_term)]])]).tocsr()
        return matrix

    def predict(self, clean_text, original_text=None):
        if self.bundle is None:
            self.load()
        matrix = self._transform(clean_text, original_text)
        return str(self.bundle["classifier"].predict(matrix)[0])

    @property
    def info(self):
        if self.bundle is None:
            self.load()
        return {"feature": self.bundle.get("feature_name"), "algorithm": self.bundle.get("model_name"),
                "labels": self.bundle["labels"], "dictionary_feature": self.bundle.get("use_dict", False)}
