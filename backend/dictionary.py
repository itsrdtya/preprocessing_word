from .preprocessing import detect_abusive_terms

def check_abusive(text):
    """Sinyal kamus terpisah; tidak mengubah kelas prediksi model."""
    terms = detect_abusive_terms(text)
    return {"detected": bool(terms), "terms": terms}
