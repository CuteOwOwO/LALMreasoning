"""Compare cross-symbol transfer to paired incorrect donor variants."""
import importlib.util
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
src=next(ROOT.parent.glob("v259_*"))/"analyze.py"
spec=importlib.util.spec_from_file_location("patch_analysis",src)
patch=importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)


if __name__=="__main__":
    path=ROOT/"scores.jsonl"
    results=patch.score(path)
    remapped=defaultdict(list)
    for line in path.open():
        row=json.loads(line)
        if row["mapping"]!="ABCD" and row["arm"]!="zero":
            remapped[row["arm"]].append(row)
    contrasts={}
    for name in ("native","within","wrong_rule","different_audio","random"):
        by_speaker=defaultdict(list)
        for a,b in zip(remapped["transfer"],remapped[name],strict=True):
            assert all(a[k]==b[k] for k in ("speaker","clip","reversed","mapping"))
            by_speaker[a["speaker"]].append(np.array(patch.outcome(a),float)-np.array(patch.outcome(b),float))
        effects=np.array([np.mean(items,axis=0) for items in by_speaker.values()])
        samples=np.random.default_rng(patch.SEED).integers(len(effects),size=(5000,len(effects)))
        contrasts[name]=dict(mean=effects.mean(0).tolist(),
            ci=np.quantile(effects[samples].mean(1),[.025,.975],axis=0).T.tolist())
    print(json.dumps(dict(arms=results,transfer_minus=contrasts),indent=2))
