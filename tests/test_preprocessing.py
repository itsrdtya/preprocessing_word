import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from preprocessing import preprocess_text, detect_abusive_terms

def test_preprocess_returns_string():
    assert isinstance(preprocess_text("Halo dunia!"), str)

def test_negation_is_preserved():
    result = preprocess_text("Saya tidak suka itu")
    assert "tidak" in result.split()

def test_dictionary_returns_list():
    assert isinstance(detect_abusive_terms("contoh teks"), list)
