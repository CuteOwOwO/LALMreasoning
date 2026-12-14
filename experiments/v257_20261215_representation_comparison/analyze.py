"""Compare paired input modality and response representation."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
fresh=next(ROOT.parent.glob("v256_*"))
spec=importlib.util.spec_from_file_location("fresh_analysis",fresh/"analyze.py")
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


if __name__=="__main__":
    dirs=sorted(ROOT.glob("omni*"))+[fresh/"omni-paraphrase-audio-ABCD"]
    results={}
    for folder in dirs:
        path=folder/"scores.jsonl"
        source=None
        if "-text-" in folder.name:
            parent=fresh if folder.name.endswith("-ABCD") else ROOT
            source=parent/folder.name.replace("-text-","-audio-")/"scores.jsonl"
        results[folder.name]=run.diagnose(path,source)
    keys=[k for k in results if "-audio-" in k]
    spread={}
    for arm in ("raw","corrected","native","external_mapping"):
        rates=[results[k][arm]["correct"]/results[k][arm]["total"] for k in keys]
        spread[arm]=float(np.ptp(rates))
    print(json.dumps(dict(conditions=results,spread=spread),indent=2))
