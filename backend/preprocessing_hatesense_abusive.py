import os
import re
import pandas as pd

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ABUSIVE_PATH = os.path.join(BASE_DIR, "abusive_hatesense_139.csv")
NORMALIZATION_PATH = os.path.join(BASE_DIR, "kamus_alay.csv")

factory = StemmerFactory()
stemmer = factory.create_stemmer()

stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())
negation_words = {"tidak", "bukan", "jangan", "belum", "tanpa"}
stopwords -= negation_words

# Kamus alay: kolom pertama = bentuk tidak baku, kolom kedua = bentuk baku.
if not os.path.isfile(NORMALIZATION_PATH):
    raise FileNotFoundError(f"Kamus normalisasi tidak ditemukan: {NORMALIZATION_PATH}")

normalisasi_df = pd.read_csv(
    NORMALIZATION_PATH, header=None, names=["tidak_baku", "baku"],
    encoding="latin1", dtype=str
).dropna()

normalisasi = {
    str(row.tidak_baku).strip().lower(): str(row.baku).strip().lower()
    for row in normalisasi_df.itertuples(index=False)
    if str(row.tidak_baku).strip() and str(row.baku).strip()
}

# Bentuk baku untuk beberapa singkatan umum sesuai padanan bahasa Indonesia.
normalisasi.update({
    "gak": "tidak", "ga": "tidak", "nggak": "tidak",
    "enggak": "tidak", "tdk": "tidak", "ndak": "tidak",
    "aja": "saja", "ajah": "saja", "yg": "yang",
    "dgn": "dengan", "krn": "karena", "udah": "sudah",
    "blm": "belum", "bgt": "banget", "bet": "banget",
    "kalo": "kalau", "loe": "kamu", "lu": "kamu",
    "gw": "saya", "gue": "saya"
})

if not os.path.isfile(ABUSIVE_PATH):
    raise FileNotFoundError(f"File abusive tidak ditemukan: {ABUSIVE_PATH}")

abusive_df = pd.read_csv(ABUSIVE_PATH)
if "ABUSIVE" not in abusive_df.columns:
    raise ValueError("Kolom 'ABUSIVE' tidak ditemukan di abusive_hatesense_139.csv.")

abusive_words = {
    str(word).strip().lower()
    for word in abusive_df["ABUSIVE"].dropna()
    if str(word).strip()
}

def _clean_tokens(text):
    """Cleaning, normalisasi kamus, dan penanganan huruf berulang."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\brt\b", " ", text)

    # 'jancokkkkk' -> 'jancok', 'bangettt' -> 'banget'
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()
    return [normalisasi.get(token, token) for token in tokens]

def preprocessing(text):
    """Preprocessing konsisten untuk data training dan input aplikasi."""
    if pd.isna(text):
        return ""

    tokens = _clean_tokens(text)

    # Kata abusive dipertahankan meskipun kebetulan masuk daftar stopword.
    tokens = [
        token for token in tokens
        if (token not in stopwords or token in abusive_words) and len(token) > 1
    ]
    tokens = [stemmer.stem(token) for token in tokens]
    return " ".join(tokens)

def _proses_entri_kamus(word_or_phrase):
    tokens = _clean_tokens(word_or_phrase)
    tokens = [token for token in tokens if len(token) > 1]
    return " ".join(stemmer.stem(token) for token in tokens)

abusive_words_processed = {
    _proses_entri_kamus(word)
    for word in abusive_words
    if _proses_entri_kamus(word)
}

def detect_abusive_terms(text):
    """Mendeteksi entri abusive pada teks yang sudah melalui normalisasi."""
    tokens = preprocessing(text).split()
    if not tokens:
        return []

    max_phrase_len = max(
        (len(term.split()) for term in abusive_words_processed),
        default=1
    )

    found = []
    for n in range(1, max_phrase_len + 1):
        for i in range(len(tokens) - n + 1):
            phrase = " ".join(tokens[i:i+n])
            if phrase in abusive_words_processed and phrase not in found:
                found.append(phrase)
    return found
