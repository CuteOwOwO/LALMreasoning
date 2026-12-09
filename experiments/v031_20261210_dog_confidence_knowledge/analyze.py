"""Match recognition before looking at knowledge and evaluate on different facts."""
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("sound", "text", "tts")
RNG_SEED = 20261210


def save(name, obj):
    (HERE/name).write_text(json.dumps(obj, indent=2)+"\n")


def confidence(row):
    probes = [row["answers"][f"recognition{i}"] for i in range(2)]
    conditional = np.array([p["conditional"][0] for p in probes])
    full = np.array([p["full"][0] for p in probes])
    odds = np.array([p["logits"][0]-np.logaddexp.reduce(p["logits"][1:]) for p in probes])
    return np.stack([conditional, full, odds])


def eligible_dist(a, b):
    if min(a[0].min(), b[0].min()) < .75:
        return None
    diff = np.abs(a-b).max(axis=1)
    if diff[0] <= .05 and diff[1] <= .05 and diff[2] <= 1:
        return float(diff[2])
    return None


def possible(points, conf):
    edges = []
    for a,b in itertools.combinations(sorted(points), 2):
        dist = eligible_dist(conf[a],conf[b])
        if dist is not None:
            edges.append((dist,a,b))
    return sorted(edges)


def scores(row, split):
    ps = [[row["answers"][f"{split}_{i}_{rev}"]["conditional"][rev] for rev in range(2)]
          for i in range(8)]
    probs = np.array(ps)
    # A tied two-option comparison gives each option half credit.
    hits = (probs > .5).astype(float) + .5*(probs == .5)
    return probs.mean(axis=1), hits.mean(axis=1)


def bootstrap(delta):
    rng = np.random.default_rng(RNG_SEED)
    pair_ix = rng.integers(len(delta), size=(10000,len(delta)))
    qs = rng.integers(8,size=(10000,8))
    joint = delta[pair_ix[:,:,None],qs[:,None,:]].mean(axis=(1,2))
    fixed = delta[pair_ix].mean(axis=(1,2))
    return dict(joint=np.quantile(joint,[.025,.975]).tolist(),fixed_items=np.quantile(fixed,[.025,.975]).tolist())


def compare(pairs, data):
    rows = []
    family = lambda k:k.rsplit("_",1)[-1]
    for dist,a,b in pairs:
        da,db = [scores(data[k],"dev")[0].mean() for k in (a,b)]
        if da == db:
            continue
        hi,lo = (a,b) if da>db else (b,a)
        rows.append(dict(high=hi,low=lo,dist=dist,dev_prob_gap=abs(da-db),
                         high_hits=scores(data[hi],"test")[1].tolist(),low_hits=scores(data[lo],"test")[1].tolist()))
    if not rows:
        return dict(n=0,rows=[])
    high,low = [np.array([r[k] for r in rows]) for k in ("high_hits","low_hits")]
    preferred_n = Counter(family(r["high"]) for r in rows)
    baselines = {}
    for mode in MODES:
        subset=[r for r in rows if mode in [family(r["high"]),family(r["low"])]]
        if subset:
            fixed=[r["high_hits"] if family(r["high"])==mode else r["low_hits"] for r in subset]
            baselines[mode]=dict(n=len(subset),fixed=float(np.mean(fixed)),select=float(np.mean([r["high_hits"] for r in subset])))
    return dict(n=len(rows),dev_prob_gap=float(np.mean([r["dev_prob_gap"] for r in rows])),
                high=float(high.mean()),low=float(low.mean()),gap=float((high-low).mean()),
                ci=bootstrap(high-low),preferred=preferred_n,baselines=baselines,
                high_by_item=high.mean(0).tolist(),low_by_item=low.mean(0).tolist(),rows=rows)


def main():
    hashes = json.loads((HERE/"complete.json").read_text())["records"]
    assert len(hashes) == 99
    data = {}
    for name,digest in hashes.items():
        path = HERE/"records"/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        r = json.loads(path.read_text())
        data[r["id"]] = r
    subjects = sorted(k for k in data if k.startswith("dog_"))
    assert len(subjects)==96
    conf = {k:confidence(data[k]) for k in subjects}
    choices = []
    overlaps = Counter()
    for i in range(32):
        edges = possible([f"dog_{i:02}_{m}" for m in MODES],conf)
        for _,a,b in edges:
            overlaps["/".join([a.split("_")[-1],b.split("_")[-1]])]+=1
        if edges:
            choices.append(edges[0])
    within = {}
    for m in MODES:
        edges = possible([s for s in subjects if s.endswith("_"+m)],conf)
        accepted, used = [],set()
        for d,a,b in edges:
            if a not in used and b not in used:
                accepted.append((d,a,b))
                used.update((a,b))
        within[m]=accepted
    save("matching.json",dict(primary=choices,within=within,eligible_edges=overlaps))
    controls = {}
    for k in ("control_dog","control_cow","control_blank"):
        controls[k]={}
        for split in ("dev","test"):
            p,h = scores(data[k],split)
            if k=="control_cow":
                h=1-h
            controls[k][split]=dict(mean=float(h.mean()),each=h.tolist())
    gate = all(controls["control_"+animal][s]["mean"]>=.75 for animal in ("dog","cow") for s in ("dev","test"))
    modes = {}
    for m in MODES:
        keys = [s for s in subjects if s.endswith("_"+m)]
        modes[m]=dict(eligible=sum(int(conf[k][0].min()>=.75) for k in keys),
                     median_conf=np.median([conf[k] for k in keys],axis=0).tolist(),
                     test_acc=float(np.mean([scores(data[k],"test")[1] for k in keys])))
    out=dict(controls=controls,gate=gate,modes=modes,primary=compare(choices,data),within={m:compare(p,data) for m,p in within.items()},numpy=np.__version__)
    save("summary.json",out)
    print("controls",controls,"overlaps",overlaps,"modes",modes)
    for label,section in [("primary",out["primary"]),*out["within"].items()]:
        print(label,{k:v for k,v in section.items() if k!="rows"})

if __name__=="__main__":
    main()
