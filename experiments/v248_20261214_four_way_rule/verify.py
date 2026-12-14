"""Cross-check the native and cached pilot runs."""
import json
from pathlib import Path

from analyze import read

root = Path(__file__).resolve().parent
result = {}
for model in ("omni","omni7b"):
    prior = read(root/model/"scores.jsonl")
    finished = read(root/(model+"-final")/"scores.jsonl")
    assert len(finished)==3072
    assert all(a==b for a,b in zip(prior,finished,strict=False))
    result[model] = dict(full_rows=len(finished),replayed_rows=len(prior),max_abcd_error=0.0)
print(json.dumps(result,indent=2))
