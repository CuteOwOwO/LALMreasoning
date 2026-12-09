"""Map natural prefix representations and freeze a geometric selector before evaluation."""
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V6 = next(ROOT.glob("v006_*"))
V7 = next(ROOT.glob("v007_*"))
V12 = next(ROOT.glob("v012_*"))
SEED = 20261209
MODES = ("sound", "text", "tts")


def rows(p):
    return list(map(json.loads, p.read_text().splitlines()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2)+"\n")


def main():
    assert not (HERE/"selection.json").exists()
    manifest = rows(V6/"manifest.jsonl")
    ix = {r["sample_id"]:r for r in rows(V6/"features_index.jsonl")}
    old = {r["sample_id"]:r for r in rows(V7/"predictions.jsonl")}
    values = []
    for r in manifest:
        f = ix[r["sample_id"]]
        assert sha(f["feature_path"]) == f["feature_sha256"]
        values.append(np.load(f["feature_path"], mmap_mode="r")[31,0].astype("float64"))
    x = np.stack(values)
    assert x.shape == (972,4096)
    labels, modes, ids, pairs, split = [np.array([r[k] for r in manifest]) for k in
        ("concept","modality","sample_id","pair_id","split")]
    train = np.where(split=="train")[0]
    test = np.where(split=="test")[0]
    assert len(set(pairs[train]) & set(pairs[test])) == 0
    lookup = {key:i for i,key in enumerate(ids)}
    resid = x.copy()
    for m in MODES:
        resid[modes==m] -= x[train[modes[train]==m]].mean(0)
    geometry, coords, all_points = {}, {}, {}
    for name, v in [("raw",x),("source_centered",resid)]:
        pca = PCA(n_components=2, svd_solver="full")
        pca.fit(v[train])
        coords[name] = pca.transform(v)
        scores = {}
        for space, array in [("full",v),("pca",coords[name])]:
            dist = euclidean_distances(array[test],array[train])
            dist[modes[test,None]==modes[train][None,:]] = np.inf
            nn = train[dist.argmin(1)]
            scores[space] = int(np.sum(labels[test]==labels[nn]))
            for i,j in zip(test,nn):
                rec = all_points.setdefault(ids[i],{})
                rec[name+"_"+space+"_neighbor"] = ids[j]
                rec[name+"_xy"] = coords[name][i].tolist()
        geometry[name] = dict(train_variance=pca.explained_variance_ratio_.tolist(), cross_source_hits=scores)
    write(HERE/"points.json",all_points)
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    colors = dict(zip(sorted(set(labels)),plt.get_cmap("tab10").colors))
    for ax,key,title,only in zip(axes,("raw","source_centered","raw"),
                ("Observed states","After removing source means","One concept in the original map"),(None,None,"cat")):
        for c in sorted(colors):
            if only and c!=only:
                continue
            for m,marker in zip(MODES,("o","s","^")):
                sel = test[(labels[test]==c)&(modes[test]==m)]
                ax.scatter(*coords[key][sel].T,s=29,marker=marker,color=colors[c],alpha=.75,
                           edgecolors="white",linewidths=.25)
        ax.set(title=title,xlabel="PC 1",ylabel="PC 2")
        if only:
            ax.set_xlim(axes[0].get_xlim());ax.set_ylim(axes[0].get_ylim())
    from matplotlib.lines import Line2D
    handles = [Line2D([],[],color=colors[c],marker="o",linestyle="",label=c) for c in colors]
    handles += [Line2D([],[],color="black",marker=m,linestyle="",label=k) for k,m in zip(MODES,"os^")]
    fig.legend(handles=handles,loc="outside lower center",ncol=6,frameon=False)
    fig.savefig(HERE/"concept_map.png",dpi=160)
    plt.close(fig)
    selected = {}
    for pair in sorted(set(pairs[test])):
        options = {}
        order = sorted(MODES,key=lambda m:hashlib.sha256((pair+m).encode()).hexdigest())
        for m in order:
            i = lookup[pair+"_"+m]
            eligible = train[(labels[train]==labels[i])&(modes[train]==m)]
            assert len(eligible)==24
            nearest = eligible[np.argsort(np.linalg.norm(x[eligible]-x[i],axis=1),kind="stable")[:5]]
            def score(js):
                return float(np.mean([old[ids[j]]["direct_reasoning"]["correct"] for j in js]))
            options[m] = dict(local=score(nearest),group=score(eligible),nearest=ids[nearest].tolist())
        selected[pair] = dict(options=options,local=max(order,key=lambda m:options[m]["local"]),
                              group=max(order,key=lambda m:options[m]["group"]))
    write(HERE/"selection.json",selected)
    # The test response file first enters here.
    responses = {}
    for r in rows(V12/"predictions.jsonl"):
        if r["sample_id"] in ix:
            responses.setdefault(r["sample_id"],{})[r["variant"]] = r["correct"]
    scored = []
    for pair,entry in selected.items():
        src = {}
        for m in MODES:
            variants = responses[pair+"_"+m]
            assert set(variants)=={f"rot{j}" for j in range(4)}
            src[m] = sum(variants.values())
        scored.append(dict(pair=pair,concept=labels[lookup[pair+"_text"]],local=src[entry["local"]],
                           group=src[entry["group"]],text=src["text"],average=np.mean(list(src.values())),
                           all_recognized=all(old[pair+"_"+m]["recognition"]["correct"] for m in MODES)))
    write(HERE/"paired_outcomes.json",scored)
    summaries = {}
    for key,records in [("all",scored),("recognized",[r for r in scored if r["all_recognized"]])]:
        groups = [[r for r in records if r["concept"]==c] for c in sorted(colors)]
        delta = np.array([sum(r["local"]-r["group"] for r in g) for g in groups])
        numbers = np.array([4*len(g) for g in groups])
        ix_boot = np.random.default_rng(SEED).integers(0,9,(10000,9))
        ci = np.quantile(delta[ix_boot].sum(1)/numbers[ix_boot].sum(1),[.025,.975]).tolist()
        summaries[key] = dict(n=len(records),hits={k:sum(r[k] for r in records) for k in
            ("local","group","text","average")},delta_ci=ci)
    inputs = [V6/"manifest.jsonl",V6/"features_index.jsonl",V7/"predictions.jsonl",V12/"predictions.jsonl",
              HERE/"map.py",HERE/"selection.json",HERE/"protocol.md"]
    output = dict(geometry=geometry,behavior=summaries,seed=SEED,python=platform.python_version(),
                  numpy=np.__version__,sklearn=sklearn.__version__,hashes={str(p):sha(p) for p in inputs},
                  checkpoint=json.loads((V6/"config.json").read_text())["model"])
    write(HERE/"summary.json",output)
    print(geometry,summaries)


if __name__=="__main__":
    main()
