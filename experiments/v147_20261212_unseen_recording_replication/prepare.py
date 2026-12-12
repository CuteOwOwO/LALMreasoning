"""Create a source-exclusive replication and freeze clip predictions before inference."""
from collections import defaultdict
import itertools
from hashlib import sha256
import json
from pathlib import Path
import random
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
HELP = run_path(str(next(HERE.parent.glob("v133_*/analyze.py"))))
V081, V129 = HELP["V081"], next(HERE.parent.glob("v129_*"))
BASE = run_path(str(V129/"prepare.py"), run_name="shared_v129")
AUDIO, START, NAMES = (BASE[k] for k in ("AUDIO","START","NAMES"))
prompt = BASE["prompt"]
SEED = 1471212


def conditional(target, events, names, row_order, shift):
    rules = "".join(f"If the target depicts {events[e]}, the answer is {names[2*e+shift]}.\n"
                    for e in (row_order,1-row_order))
    return START+rules+f"Target: {target}\nReply with the first name only.\n"


def make_jobs(targets, events, name_list):
    jobs = []
    for table, row, op, event, mode in itertools.product(range(2), range(2),
        ("direct", "conditional"), range(2), ("sound","text")):
        # Couple column order to row and table so there are two orthogonal placements.
        shift, col = table ^ row, row
        t = targets[event]
        names = name_list[4*table:4*table+4]
        if mode=="text":
            target, waves = t["phrase"], []
        else:
            target, waves = AUDIO, [{"path":t["paths"]["sound"],"sha":t["sha"]["sound"]}]
        text = (prompt(target, events, names, row, col, "direct", shift, 0) if op=="direct"
                else conditional(target,events,names,row,shift))
        jobs.append(dict(task=op,mode=mode,event=event,table=table,row_order=row,
                         col_order=col, shift=shift, labels=names,waves=waves,
                         gold=2*event+shift,prefix=text))
    return jobs


def main():
    raw = (V129/"manifest.json").read_bytes()
    old = json.loads(raw)["blocks"]
    excluded = {t["source"] for b in old for t in b["targets"]}
    candidates = defaultdict(list)
    available = (V081/"manifest.json").read_bytes()
    mapping = {b["pair"]:(b["events"], [t["category"] for t in b["targets"]]) for b in old}
    for t in json.loads(available):
        if t["source"] not in excluded:
            candidates[t["category"]].append(t)
    rng=random.Random(SEED)
    used=set(excluded)
    blocks=[]
    for pair,(events, concepts) in sorted(mapping.items()):
        chosen=[]
        names=rng.sample(NAMES,8)
        existing={tuple(j["labels"]) for b in old if b["pair"]==pair for j in b["jobs"]}
        while any(tuple(names[4*i:4*i+4]) in existing for i in range(2)):
            names=rng.sample(NAMES,8)
        for c in concepts:
            pool=candidates[c].copy()
            rng.shuffle(pool)
            picked=[]
            for item in pool:
                if item["source"] not in used:
                    picked.append(item)
                    used.add(item["source"])
                if len(picked)==8:
                    break
            assert len(picked)==8
            chosen.append(picked)
        for targets in zip(*chosen,strict=True):
            blocks.append(dict(id=len(blocks),pair=pair,targets=targets,
                               jobs=make_jobs(targets,events,names)))
    assert len(blocks)==88 and len(used)==len(excluded)+176
    freeze_predictions(old, blocks)
    prediction=HERE/"predictions.json"
    with (HERE/"manifest.json").open("x") as f:
        json.dump(dict(seed=SEED,parent=sha256(raw).hexdigest(),bank=sha256(available).hexdigest(),
                       predictions=sha256(prediction.read_bytes()).hexdigest(), blocks=blocks),
                  f,separators=(",",":"))


def freeze_predictions(old, new):
    acoustic=json.loads((V081/"acoustic_style_features.json").read_text())
    index={f.stem:f for f in V081.glob("shard*/*_sound.json")}
    records=[]
    for train, blocks in [(True,old),(False,new)]:
        for b in blocks:
            for t in b["targets"]:
                raw=index[t["id"]+"_sound"].read_bytes()
                prior=json.loads(raw)
                assert str(prior["source"])==str(t["source"])
                rec, probes=HELP["diagnostic"](prior)
                meta=[t["id"],t["category"],train,rec,acoustic[t["id"]+"_sound"][1:5],
                      [*probes,min(probes)],sha256(raw).hexdigest()]
                records.append(meta)
    ids,category,fit,rec,acoustics,probes,hashes=map(np.asarray,zip(*records))
    cols=[rec,acoustics,probes]
    tr,te=[],[]
    centered=HELP["centered"]
    for col in cols:
        x=centered(col[fit],category[fit])
        z=centered(col[~fit],category[~fit])
        scale=np.maximum(x.std(axis=0),1e-12)
        x,z=x/scale,z/scale
        norm=max(np.sqrt(np.square(x).sum(axis=1).mean()),1e-12)
        tr.append(x/norm)
        te.append(z/norm)
    _,data,_,_=HELP["load_outcomes"](True)
    y=centered([np.mean(data[k,0,"direct"]) for k in ids[fit]],category[fit])
    features={"recognition":rec[~fit].mean(axis=1)}
    for limit,title in [(2,"recognition_and_acoustics"),(3,"also_probe")]:
        x,z=np.column_stack(tr[:limit]),np.column_stack(te[:limit])
        features[title]=z@x.T@np.linalg.solve(x@x.T+.5*np.eye(len(x)),y)
    result={k:dict(probabilities=(1/(1+np.exp(-rec[~fit][i]))).tolist(),
                   scores={m:v[i] for m,v in features.items()}, probe_source_sha256=hashes[~fit][i])
            for i,k in enumerate(ids[~fit])}
    with (HERE/"predictions.json").open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
