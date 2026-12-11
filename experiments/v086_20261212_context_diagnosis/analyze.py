"""Analyze the frozen overnight experiment suite."""
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V85 = next(ROOT.glob("v085_*"))
SEED = 861212


def score(j,p):
    labels=j["labels"]
    z=np.array(p["logits"])
    winner=np.flatnonzero(z==max(z))
    q=np.exp(z-max(z))
    q/=q.sum()
    g=j["gold"]
    ans=dict(q=q.tolist(),pred=int(winner[0]) if len(winner)==1 else None)
    if g is not None:
        ans.update(acc=float(np.mean(winner==g)),strict=bool(len(winner)==1 and winner[0]==g),
                   wrong=bool(g not in winner), margin=float(z[g]-max(np.delete(z,g))),
                   global_acc=float(p["top"]==labels[g]))
    return ans


def load(version):
    directory=next(ROOT.glob(f"v{version:03d}_*"))
    manifest=directory/"jobs.json"
    digest=sha256(manifest.read_bytes()).hexdigest()
    data=json.loads(manifest.read_text())
    results=[]
    for b in data["blocks"]:
        p=json.loads((directory/f"block_{b['id']:03}.json").read_text())
        assert p["id"]==b["id"] and p["manifest_hash"]==digest
        assert len(b["jobs"])==len(p["predictions"])
        for j,v in zip(b["jobs"],p["predictions"],strict=True):
            assert v["audio_segments"]==len(j["waves"])
            assert len(v["logits"])==len(j["labels"])==len(v["probs"])
            assert np.isfinite(v["logits"]+v["probs"]).all() and 0 < sum(v["probs"]) <= 1.00001
            results.append(dict(**j,**v,**score(j,v),pair=b["pair"],block=b["id"]))
    return directory,data["blocks"],results


def mean(values):
    return float(np.mean(values))


def grouped(rows, fields, metrics):
    buckets=defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in fields)].append(r)
    return {"/".join(map(str,k)):dict(n=len(v),**{m:mean([r[m] for r in v]) for m in metrics})
            for k,v in sorted(buckets.items())}


def cluster(values):
    a=np.array(list(values.values()))
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(a),(2000,len(a)))
    return dict(n_pairs=len(a),mean=float(a.mean()),
                ci95=np.quantile(a[draws].mean(axis=1),[.025,.975]).tolist(),per_pair=values)


def diagnosis(rows):
    raw={}
    for path in V85.glob("block_*.json"):
        b=json.loads(path.read_text())
        for j in b["results"]:
            if j["kind"]=="assignment":
                k=int(path.stem.split("_")[-1]),j["t"],j["order"],j["inv"],j["rules"],j["query"]
                a=dict(logits=j["logits"],top=j["top"])
                raw[k]=score(j,a)
    episodes=defaultdict(dict)
    for r in rows:
        k=tuple(r[x] for x in ("block","t","order","inv","rules","query"))
        assert r["kind"] not in episodes[k]
        episodes[k][r["kind"]]=r
    assert episodes.keys()==raw.keys()
    joined=[]
    for (b,t,o,inv,r,q),ds in episodes.items():
        answer=raw[b,t,o,inv,r,q]
        p=ds["row"]["position"]
        assert len(ds)==5 and p==t^o
        joined.append(dict(block=b,t=t,order=o,inv=inv,pair=ds["row"]["pair"],rules=r,query=q,
                           position=p+1,recognizes=all(ds[f"recognition{i}"]["strict"] for i in (0,1)),
                           finds_row=ds["row"]["strict"],row_acc=ds["row"]["acc"],
                           reads_gold_name=ds[f"name{p}"]["strict"],
                           reads_both_names=all(ds[f"name{i}"]["strict"] for i in (0,1)),
                           assigns=answer["acc"],assigns_wrong=answer["wrong"],assignment_margin=answer["margin"]))
    stats=grouped(joined,("rules","query","position"),
                  ("recognizes","finds_row","row_acc","reads_gold_name","reads_both_names","assigns","assigns_wrong"))
    fails=Counter(str((x["position"],x["recognizes"],x["finds_row"],x["reads_gold_name"]))
                  for x in joined if x["rules"]=="text" and x["query"]=="sound" and x["assigns_wrong"])
    return dict(cells=stats, failure_patterns=fails, episodes=joined)


def neutral(rows):
    indexed={}
    for r in rows:
        r["q_last"]=r["q"][r["last"]]
        r["p_last"]=r["probs"][r["last"]]
        r["conflict"]=int(r["last"]!=r["last_option"])
        k=tuple(r[x] for x in ("pair","t","order","inv","reverse","query"))
        assert k not in indexed
        indexed[k]=r
    signal=defaultdict(list)
    decision_signal=defaultdict(list)
    option=defaultdict(list)
    for pair,order,inv,reverse in product(sorted({r["pair"] for r in rows}),range(2),range(2),range(2)):
        first=indexed[pair,order,order,inv,reverse,"sound"]
        last=indexed[pair,1^order,order,inv,reverse,"sound"]
        assert last["gold"]==last["last"] and first["gold"]!=first["last"]
        signal[pair].append(last["q_last"]-first["q_last"])
        decision_signal[pair].append(last["acc"]+first["acc"]-1)
        if reverse==0:
            for t in (0,1):
                neutral_rows=[indexed[pair,t,order,inv,k,"silence"] for k in (0,1)]
                by_alignment=sorted(neutral_rows,key=lambda x:x["conflict"])
                option[pair].append(by_alignment[0]["q_last"]-by_alignment[1]["q_last"])
    silence=defaultdict(list)
    for r in rows:
        if r["query"]=="silence":
            silence[r["pair"]].append(r["q_last"])
    return dict(cells=grouped(rows,("query","conflict"),("p_last","q_last")),
                real_accuracy=grouped([r for r in rows if r["query"]=="sound"],("conflict",),("acc","global_acc")),
                silence_last=cluster({k:mean(v) for k,v in silence.items()}),
                sound_swap=cluster({k:mean(v) for k,v in signal.items()}),
                sound_swap_decision=cluster({k:mean(v) for k,v in decision_signal.items()}),
                silence_option_alignment=cluster({k:mean(v) for k,v in option.items()}))


def four(rows):
    transitions=defaultdict(lambda: np.zeros((4,4),dtype=int))
    ties=Counter()
    for r in rows:
        if r["n"]!=4:
            continue
        if r["pred"] is None:
            ties[r["query"]]+=1
        else:
            pos=r["names_by_row"].index(r["pred"])
            transitions[r["query"]][r["position"],pos]+=1
    return dict(cells=grouped(rows,("n","query","position"),("acc","global_acc","margin")),
                confusion={k:v.tolist() for k,v in transitions.items()},ties=ties)


def factorial(rows,version):
    metrics=("acc","margin","global_acc")
    cells=grouped([r for r in rows if r["kind"]=="assignment"],("setting","query","position"),metrics)
    primary={}
    paired=defaultdict(list)
    for r in rows:
        if r["kind"]=="assignment":
            paired[r["pair"],r["setting"],r["query"],r["position"]].append(r)
    pairs=sorted({r["pair"] for r in rows})
    for metric in metrics:
        def m(pair,s,q,p):
            return mean([r[metric] for r in paired[pair,s,q,p]])
        if version==89:
            primary[metric]={}
            for q in ("text","sound"):
                primary[metric][q]=cluster({
                    pair:(m(pair,"between",q,1)-m(pair,"between",q,0))
                    -(m(pair,"before",q,1)-m(pair,"before",q,0)) for pair in pairs})
        elif version==90:
            primary[metric]={q:cluster({pair:mean([m(pair,"alias",q,p)-m(pair,"canonical",q,p)
                                                   for p in (0,1)]) for pair in pairs}) for q in ("text","sound")}
            primary[metric]["text_minus_sound"]=cluster({
                pair:mean([m(pair,"alias","text",p)-m(pair,"canonical","text",p)
                         -m(pair,"alias","sound",p)+m(pair,"canonical","sound",p) for p in (0,1)])
                for pair in pairs})
    result=dict(cells=cells,primary=primary)
    if version==89:
        distances=defaultdict(set)
        lengths=defaultdict(set)
        for r in rows:
            distances[r["setting"]].add(tuple(r["rule_target_distances"]))
            lengths[r["block"],r["t"],r["order"],r["inv"],r["query"]].add((r["setting"],r["tokens"]))
        result["distances"]={k:sorted(v) for k,v in distances.items()}
        result["equal_total_length_fraction"]=mean([len({n for s,n in v if s!="none"})==1 for v in lengths.values()])
    else:
        result["alias_controls"]=grouped([r for r in rows if r["kind"]=="alias_control"],("setting",),metrics)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("versions",type=int,nargs="*",default=list(range(86,91)))
    args=parser.parse_args()
    for version in args.versions:
        directory,blocks,rows=load(version)
        fit={86:diagnosis,87:neutral,88:four}.get(version)
        result=fit(rows) if fit else factorial(rows,version)
        result.update(n_predictions=len(rows), n_blocks=len(blocks))
        path=directory/"summary.json"
        output=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
        if path.exists():
            assert path.read_text()==output
        else:
            path.write_text(output)
        print(version,len(rows),flush=True)

if __name__=="__main__":
    main()
