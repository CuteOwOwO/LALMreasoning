"""Repeat the shared protocol after checking the precomputed predictions."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v271_*"))
spec = importlib.util.spec_from_file_location("matched_query_replay", PARENT / "measure.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def check_seal():
    sealed = json.loads((ROOT / "predictions.json").read_text())
    assert hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest() == sealed["material_sha"]
    assert hashlib.sha256((ROOT / "PLAN.md").read_bytes()).hexdigest() == sealed["plan_sha"]
    for model, saved_hash in sealed["discovery_sha"].items():
        assert hashlib.sha256((PARENT/model/"summary.json").read_bytes()).hexdigest() == saved_hash
    assert hashlib.sha256((PARENT/"measure.py").read_bytes()).hexdigest() == sealed["inference_sha"]
    assert hashlib.sha256((PARENT/"analyze.py").read_bytes()).hexdigest() == sealed["analysis_sha"]


if __name__ == "__main__":
    check_seal()
    parent.main(sys.argv[1], ROOT, ROOT, full=True)
