"""Compare between-concept distance rankings with exact joint label permutations."""
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
V6 = next(HERE.parent.glob("v006_*"))
MODES = ("sound","text","tts")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def normalized_ranks(vector):
    ranks = rankdata(vector)
    ranks -= ranks.mean()
    return ranks / np.linalg.norm(ranks)


def main():
    assert not (HERE/"shape.json").exists()
    load = lambda p: list(map(json.loads,p.read_text().splitlines()))
    manifest = load(V6/"manifest.jsonl")
    ix = {r["sample_id"]:r for r in load(V6/"features_index.jsonl")}
    labels = sorted({r["concept"] for r in manifest})
    assert len(labels)==9
    matrices = {}
    distances = {}
    for mode,split in itertools.product(MODES,("train","test")):
        centers = []
        for label in labels:
            vals = []
            for row in manifest:
                if (row["modality"],row["concept"],row["split"])==(mode,label,split):
                    f = ix[row["sample_id"]]
                    assert sha(f["feature_path"])==f["feature_sha256"]
                    vals.append(np.load(f["feature_path"],mmap_mode="r")[31,0].astype("float64"))
            assert len(vals)==(24 if split=="train" else 6)
            centers.append(np.mean(vals,axis=0))
        d = pdist(centers)
        distances[mode+"_"+split]=d.tolist()
        matrices[mode,split]=squareform(normalized_ranks(d))
    left,right=np.triu_indices(9,1)
    perms=np.array(list(itertools.permutations(range(9))),dtype=np.int8)
    assert len(perms)==362880
    results = {}
    for a,b in itertools.combinations_with_replacement(MODES,2):
        a1=matrices[a,"train"][left,right]
        a2=matrices[a,"test"][left,right]
        b1=matrices[b,"test"]
        b2=matrices[b,"train"]
        observed=(a1 @ b1[left,right]+a2 @ b2[left,right])/2
        entry={"rho":observed}
        if a!=b:
            exceed=0
            for start in range(0,len(perms),8192):
                block=perms[start:start+8192]
                idx=(block[:,left],block[:,right])
                null=(b1[idx]@a1+b2[idx]@a2)/2
                exceed+=int(np.sum(null>=observed-1e-12))
            entry.update(p=exceed/len(perms),n_ge=exceed,n_perms=len(perms))
            jack=[]
            for i in range(9):
                keep=(left!=i)&(right!=i)
                jack.append(float((normalized_ranks(a1[keep]) @ normalized_ranks(b1[left,right][keep])+
                                   normalized_ranks(a2[keep]) @ normalized_ranks(b2[left,right][keep]))/2))
            entry["leave_class_out"]=dict(zip(labels,jack))
        results[a+"_"+b]=entry
    out=dict(labels=labels,distances=distances,results=results,python=platform.python_version(),
             numpy=np.__version__,scipy=scipy.__version__,revision=json.loads((V6/"config.json").read_text())["model"],
             hashes={str(p):sha(p) for p in (HERE/"shape.py",HERE/"protocol.md",V6/"features_index.jsonl",V6/"manifest.jsonl")})
    (HERE/"shape.json").write_text(json.dumps(out,indent=2)+"\n")
    for k,v in results.items():
        vals=list(v.get("leave_class_out",{}).values())
        print(k,v["rho"],v.get("p"),(min(vals),max(vals)) if vals else "")


if __name__=="__main__":
    main()
