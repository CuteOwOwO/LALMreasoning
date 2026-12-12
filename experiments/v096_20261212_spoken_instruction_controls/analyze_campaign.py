"""Audit each version and compare question effects on matched target routes."""
from collections import defaultdict
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(next(ROOT.glob("v086_*"))))
from analyze import load, grouped, cluster, mean

METRICS=("acc","global_acc","margin")


def write(path,out):
    body=json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if path.exists():
        assert path.read_text()==body
    else:
        path.write_text(body)


def collect(version):
    d,blocks,rows=load(version)
    by_id={b["id"]:b for b in blocks}
    for r in rows:
        r["split"]=by_id[r["block"]]["split"]
    fields=("split","rule","target","question_route","position","reverse")
    report=dict(version=version,n_predictions=len(rows),n_blocks=len(blocks),
                cells=grouped(rows,fields,METRICS))
    write(d/"summary.json",report)
    return report,rows


def contrast(conditions,query_route,a,b,split,metric):
    def keyed(rows):
        out={}
        for r in rows:
            if r["split"]!=split:
                continue
            key=tuple(r[k] for k in ("pair","block","t","order","inv","question_route"))
            assert key not in out
            out[key]=r[metric]
        return out
    aa,bb=keyed(conditions[a]),keyed(conditions[b])
    assert aa.keys()==bb.keys()
    values=defaultdict(list)
    at_text,at_spoken=defaultdict(list),defaultdict(list)
    txt_gain,other_gain=defaultdict(list),defaultdict(list)
    for key,val in aa.items():
        if key[-1]!="text":
            continue
        spoken=(*key[:-1],query_route)
        gap_text=val-bb[key]
        gap_voice=aa[spoken]-bb[spoken]
        values[key[0]].append(gap_text-gap_voice)
        at_text[key[0]].append(gap_text)
        at_spoken[key[0]].append(gap_voice)
        txt_gain[key[0]].append(aa[spoken]-val)
        other_gain[key[0]].append(bb[spoken]-bb[key])
    def est(rows):
        return cluster({k:mean(v) for k,v in rows.items()})
    return dict(text_question_gap=est(at_text),spoken_question_gap=est(at_spoken),shrinkage=est(values),
                written_target_change=est(txt_gain),other_target_change=est(other_gain))


def main():
    versions=list(range(96,116))
    summaries={}
    core={}
    control=[]
    counterfactual=[]
    for v in versions:
        summary,rows=collect(v)
        summaries[v]=summary["n_predictions"]
        if 98<=v<=106:
            core[rows[0]["rule"],rows[0]["target"]]=rows
        elif v==96:
            control=rows
        elif v==112:
            counterfactual=rows
        print(v,summary["n_predictions"],flush=True)
    comparisons={}
    for (r,t) in core:
        if t=="text":
            continue
        for voice in ("slt","awb"):
            for split in ("new","reused"):
                comparisons[f"{r}/text_vs_{t}/{voice}/{split}"]={
                    m:contrast(core,voice,(r,"text"),(r,t),split,m) for m in METRICS}
    baseline={tuple(r[k] for k in ("block","t","order","question_route","target")):r
              for target in ("text","sound") for r in core["text",target] if r["inv"]==0}
    flips=defaultdict(list)
    for r in counterfactual:
        k=tuple(r[x] for x in ("block","t","order","question_route","target"))
        a=baseline[k]
        assert a["gold"]==1-r["gold"] and a["labels"]==r["labels"]
        flips[r["target"],r["question_route"]].append(a["strict"] and r["strict"])
    both={f"{t}/{q}":dict(n=len(v),both_correct=mean(v)) for (t,q),v in flips.items()}
    report=dict(counts=summaries,total=sum(summaries.values()),
                instruction=grouped(control,("question_route",),METRICS),
                paired_effects=comparisons,counterfactual_both_correct=both)
    write(HERE/"campaign_summary.json",report)

if __name__=="__main__":
    main()
