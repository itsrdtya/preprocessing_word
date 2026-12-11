import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from model import HateSenseModel

def test_model_reports_missing_artifact(tmp_path):
    model = HateSenseModel(tmp_path / "not_found.joblib")
    try:
        model.load()
    except FileNotFoundError:
        assert True
    else:
        assert False, "Seharusnya memberi tahu bahwa model belum tersedia"
