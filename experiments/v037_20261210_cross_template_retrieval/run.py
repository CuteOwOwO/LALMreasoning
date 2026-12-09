"""Stress-test closed-set retrieval and confidence-based abstention."""
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
V36 = next(HERE.parent.glob("v036_*"))
V6 = next(HERE.parent.glob("v006_*"))
sys.path.insert(0,str(V36))
from analyze import load, sha


def distances(query, text):
    delta = query[:, :, None, None, :] - text[None, None, :, :, :]
    return np.median(np.einsum("...i,...i->...",delta,delta),axis=-1)


def ranked(distance):
    idx = distance.argmin(axis=2)
    two = np.partition(distance, 1, axis=-1)[...,:2]
    return idx, two[...,1] - two[...,0]


def main():
    data, concepts, model = load(V6)
    out = dict(model=model,concepts=concepts,numpy=np.__version__,scipy=scipy.__version__,
               hashes={p.name:sha(p) for p in [V6/"features_index.jsonl",HERE/"protocol.md",Path(__file__),V36/"analyze.py"]},
               sources={})
    for mode, i in (("sound",0),("tts",2)):
        source = {}
        z = data[i]
        t = data[1]
        true = np.arange(9)[:,None]
        zfit,tfit = z[:,:18],t[:,:18]
        for kind in ("raw","centered"):
            a,b = (0,0) if kind=="raw" else (zfit.mean((0,1)), tfit.mean((0,1)))
            dist = distances(z[:,30:]-a,tfit-b)
            idx,_ = ranked(dist)
            assignment = []
            for j in range(6):
                r,c = linear_sum_assignment(dist[:,j])
                assignment.append(int((r==c).sum()))
            source[kind]=dict(hits=int((idx==true).sum()),predictions=idx.tolist(),assignment=assignment)
        opened = []
        for unseen in range(9):
            seen = np.array([j for j in range(9) if j!=unseen])
            a,b = zfit[seen].mean((0,1)),tfit[seen].mean((0,1))
            _,cal = ranked(distances(z[seen,18:30]-a,tfit[seen]-b))
            cutoff = np.quantile(cal,.1,method="lower")
            idx,gap = ranked(distances(z[:,30:]-a,tfit[seen]-b))
            accept = gap>=cutoff
            opened.append(dict(unknown=concepts[unseen],cutoff=float(cutoff),
                               unknown_reject=int((~accept[unseen]).sum()),
                               known_accept=int(accept[seen].sum()),
                               known_accept_correct=int((accept[seen] & (seen[idx[seen]]==true[seen])).sum())))
        source["open"] = opened
        out["sources"][mode]=source
    with (HERE/"summary.json").open("x") as fp:
        json.dump(out,fp,indent=2)
        fp.write("\n")
    for mode, source in out["sources"].items():
        print(mode, [(k,v["hits"],sum(v["assignment"])) for k,v in source.items() if k!="open"],
              {k:sum(r[k] for r in source["open"]) for k in ("unknown_reject","known_accept","known_accept_correct")})


if __name__ == "__main__":
    main()
