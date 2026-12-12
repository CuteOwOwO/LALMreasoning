"""Apply a text-derived operation kernel and test transfer of one mixture weight."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load, recognition

V129 = next(HERE.parent.glob("v129_*"))


def softmax(logits):
    x = np.exp(np.asarray(logits) - max(logits))
    return x / x.sum()


def load_model_recognition():
    rec = {}
    for b, items in load(next(HERE.parent.glob("v126_*")), "omni"):
        for e in range(2):
            margin = recognition(items, e)
            prob = np.mean([1/(1+np.exp(-margin["sound", r])) for r in (0, 1)])
            rec[b["id"], e] = prob
    return rec


def read(path, rec):
    for b, items in load(path, "omni"):
        def key(j):
            return tuple(j.get(k,0) for k in ("table","task","row_order","col_order","shift"))
        dist = {(key(j),j["mode"],j["event"]):softmax(r["logits"]) for j,r in items}
        for j, _ in items:
            if j["mode"] != "sound":
                continue
            k,e = key(j),j["event"]
            p = rec[b["id"],e]
            a, c = [dist[k,"text",i] for i in (e,1-e)]
            yield (b["pair"], k[0], k[1], dist[k,"sound",e], dist[k,"silence",0],
                   p*a+(1-p)*c, (a+c)/2)


def score():
    rec = load_model_recognition()
    pair, tbl, op, y, quiet, named, uniform = map(np.asarray, zip(*read(V129, rec)))
    extra = {}
    for folder in [next(HERE.parent.glob("v136_*"))] + (
        [next(HERE.parent.glob("v142_*"))] if len(sys.argv)>1 else []
    ):
        extra[folder.name[:4]] = list(map(np.asarray, zip(*read(folder,rec))))
    outputs = {}
    version = "predeclared" if len(sys.argv)>1 else "results"
    for arm, base in (("recognition",named),("uniform",uniform),("silence",quiet)):
        weights = {}
        for p in np.unique(pair):
            train = (pair!=p)&(tbl==0)&(op=="direct")
            grid = np.arange(101)/100
            errors = [abs(w*base[train]+(1-w)*quiet[train]-y[train]).sum(axis=1).mean()/2 for w in grid]
            weights[p] = float(grid[np.argmin(errors)])
        outputs[arm] = {"weights":{str(k):v for k,v in weights.items()},"tests":{}}
        def evaluate(rows, ver, use):
            p, t, task, target, blank, by_rec, by_unif = rows
            component = {"recognition":by_rec, "uniform":by_unif, "silence":blank}[arm]
            w = np.asarray([weights[q] for q in p])[:,None]
            hat = w*component + (1-w)*blank
            for o in np.unique(task):
                sel = (task==o)&use
                obs = target[sel]
                pred = hat[sel]
                result = dict(n=len(obs), tv=float(np.mean(abs(obs-pred).sum(axis=1)/2)),
                              agreement=float(np.mean(obs.argmax(axis=1)==pred.argmax(axis=1))))
                outputs[arm]["tests"][ver+"/"+o] = result
        evaluate((pair,tbl,op,y,quiet,named,uniform),"v129",tbl==1)
        for ver, rows in extra.items():
            evaluate(rows,ver,np.ones(len(rows[0]),dtype=bool))
    (HERE/(version+".json")).write_text(json.dumps(outputs,indent=2)+"\n")
    print({a:{k:round(v["tv"],3) for k,v in d["tests"].items()} for a,d in outputs.items()})


if __name__=="__main__":
    score()
