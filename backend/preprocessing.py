from pathlib import Path
import re
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = Path(__file__).resolve().parent
DICT_DIR = BASE_DIR / "dictionaries"

class TextPreprocessor:
    """Preprocessing teks yang dipakai bersama saat training dan prediksi."""
    def __init__(self, normalisasi_path=None, abusive_path=None):
        normalisasi_path = Path(normalisasi_path or DICT_DIR / "kamus_alay.csv")
        abusive_path = Path(abusive_path or DICT_DIR / "abusive_hatesense_139.csv")
        self.stemmer = StemmerFactory().create_stemmer()
        self.stopwords = set(StopWordRemoverFactory().get_stop_words())
        self.stopwords -= {"tidak", "bukan", "jangan", "belum", "tanpa"}
        self.normalisasi = self._load_normalisasi(normalisasi_path)
        self.abusive_words = self._load_abusive(abusive_path)
        self.abusive_stems = {self._stem_phrase(w) for w in self.abusive_words}
        self.abusive_stems.discard("")

    @staticmethod
    def _load_normalisasi(path):
        if not path.exists():
            raise FileNotFoundError(f"Kamus normalisasi tidak ditemukan: {path}")
        df = pd.read_csv(path, header=None, names=["asal", "baku"], encoding="latin1", dtype=str).dropna()
        pairs = {str(r.asal).strip().lower(): str(r.baku).strip().lower() for r in df.itertuples(index=False)
                 if str(r.asal).strip() and str(r.baku).strip()}
        pairs.update({"gak":"tidak", "ga":"tidak", "nggak":"tidak", "enggak":"tidak", "tdk":"tidak",
                      "ndak":"tidak", "aja":"saja", "ajah":"saja", "yg":"yang", "dgn":"dengan",
                      "krn":"karena", "udah":"sudah", "blm":"belum", "bgt":"banget", "bet":"banget",
                      "kalo":"kalau", "loe":"kamu", "lu":"kamu", "gw":"saya", "gue":"saya"})
        return pairs

    @staticmethod
    def _load_abusive(path):
        if not path.exists():
            raise FileNotFoundError(f"Kamus abusive tidak ditemukan: {path}")
        df = pd.read_csv(path, encoding="utf-8-sig")
        if "ABUSIVE" not in df.columns:
            raise ValueError("Kolom ABUSIVE tidak ditemukan pada kamus.")
        return {str(x).strip().lower() for x in df["ABUSIVE"].dropna() if str(x).strip()}

    def _tokens(self, text):
        text = str(text or "").lower()
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"\brt\b", " ", text)
        text = re.sub(r"([a-z])\1{2,}", r"\1", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        return [self.normalisasi.get(t, t) for t in text.split()]

    def _stem_phrase(self, phrase):
        return " ".join(self.stemmer.stem(t) for t in self._tokens(phrase) if len(t) > 1)

    def preprocess(self, text):
        if text is None or pd.isna(text):
            return ""
        tokens = [t for t in self._tokens(text)
                  if len(t) > 1 and (t not in self.stopwords or t in self.abusive_words)]
        return " ".join(self.stemmer.stem(t) for t in tokens)

    def detect_abusive(self, text):
        tokens = self.preprocess(text).split()
        found = []
        max_len = max((len(x.split()) for x in self.abusive_stems), default=1)
        for n in range(1, max_len + 1):
            for i in range(len(tokens) - n + 1):
                phrase = " ".join(tokens[i:i+n])
                if phrase in self.abusive_stems and phrase not in found:
                    found.append(phrase)
        return found

preprocessor = TextPreprocessor()
def preprocess_text(text):
    return preprocessor.preprocess(text)
def detect_abusive_terms(text):
    return preprocessor.detect_abusive(text)
