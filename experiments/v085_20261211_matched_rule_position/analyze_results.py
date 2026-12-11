"""Audit the frozen cohort, then estimate preregistered paired contrasts."""
import itertools
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("text", "sound")


def audit_cohort(blocks):
    v84 = next(HERE.parent.glob("v084_*"))
    avoided, old_pairs = set(), set()
    for path in v84.glob("block_*.json"):
        b = json.loads(path.read_text())
        avoided.update(r["source"] for r in b["examples"]+b["targets"])
        old_pairs.add(frozenset(r["category"] for r in b["examples"]))
    targets, supports, categories = [], {}, {}
    for b in blocks:
        p = b["pair"]
        ex, ts = b["examples"], b["targets"]
        keys = tuple(r["category"] for r in ex)
        assert keys == tuple(r["category"] for r in ts) and frozenset(keys) not in old_pairs
        assert all(r["fold"]==1 for r in ex) and all(r["fold"]!=1 for r in ts)
        assert supports.setdefault(p, ex) == ex
        assert categories.setdefault(p,keys) == keys
        targets.extend(r["source"] for r in ts)
    sources = [r["source"] for ex in supports.values() for r in ex] + targets
    assert len(set(sources)) == len(sources) and not avoided.intersection(sources)
    assert len(set(k for pair in categories.values() for k in pair)) == 2*len(categories)
    return dict(sources=len(sources),targets=len(targets),classes=2*len(categories),pairs=len(categories))


def main():
    data=json.loads((HERE/"manifest.json").read_text())
    blocks=data["blocks"]
    cohort=audit_cohort(blocks)
    groups=defaultdict(list)
    diagnostic=defaultdict(list)
    tied=Counter()
    joint=Counter()
    for i,b in enumerate(blocks):
        raw=json.loads((HERE/f"block_{i:03d}.json").read_text())
        assert b==raw["block"]
        keys=set()
        contexts=defaultdict(dict)
        for row in raw["results"]:
            kind, t, order, inv = (row[k] for k in ("kind","t","order","inv"))
            r,q = row["rules"],row["query"]
            gold=row["gold"]
            key=(t,order,inv,r,q,kind,row["option_order"])
            assert key not in keys
            keys.add(key)
            assert row["audio_segments"]==2*(r=="sound")+(q=="sound")
            assert np.isfinite(row["probs"]+row["logits"]).all()
            margin=row["logits"][gold]-row["logits"][1-gold]
            acc=.5 if margin==0 else float(margin>0)
            if kind=="assignment":
                assert gold==t^inv and row["labels"]==["David","Ben"]
                vals=[acc,float(row["top"]==row["labels"][gold]),margin]
                groups[b["pair"],r,q,t^order].append(vals)
                tied[r,q]+=int(margin==0)
                if inv==0 and r==q=="sound":
                    contexts[t,order]["answer"]=margin
            else:
                assert inv==0 and r==q=="sound"
                idx=t if kind=="Target" else order^int(kind.startswith("Example 2"))
                assert gold==idx^row["option_order"]
                diagnostic[kind].append(acc)
                contexts[t,order][kind,row["option_order"]]=margin
        assert len(keys)==64 and len(contexts)==4
        for ctx in contexts.values():
            answer=ctx.pop("answer")
            assert len(ctx)==8
            if min(ctx.values())>0:
                joint["all_checks_pass"]+=1
                joint["correct" if answer>0 else "wrong" if answer<0 else "tie"]+=1
    pairs=sorted({b["pair"] for b in blocks})
    rng=np.random.default_rng(data["seed"])
    draws=rng.integers(0,len(pairs),(2000,len(pairs)))
    def estimate(x):
        return dict(mean=float(x.mean()),ci95=np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist())
    by_metric={}
    for ix,metric in enumerate(("candidate_accuracy","vocabulary_top1","correct_logit_margin")):
        cells={}
        pooled={}
        for r,q,p in itertools.product(MODES,MODES,(0,1)):
            a=[np.array(groups[k,r,q,p])[:,ix] for k in pairs]
            cells[r,q,p]=np.array([v.mean() for v in a])
            pooled[f"{r}/{q}/{p+1}"]=float(np.concatenate(a).mean())
        g={(r,p):cells[r,"text",p]-cells[r,"sound",p] for r in MODES for p in (0,1)}
        contrasts={r:g[r,0]-g[r,1] for r in MODES}
        interaction=contrasts["text"]-contrasts["sound"]
        by_metric[metric]=dict(
            cells={f"{r}/{q}/{p+1}":estimate(v) for (r,q,p),v in cells.items()},
            target_weighted_cells=pooled,
            gaps={f"{r}/{p+1}":estimate(v) for (r,p),v in g.items()},
            mean_gap={r:estimate((g[r,0]+g[r,1])/2) for r in MODES},
            gap_position_difference={r:estimate(v) for r,v in contrasts.items()},
            interaction=estimate(interaction),pair_interactions=interaction.tolist())
    result=dict(cohort=cohort,blocks=len(blocks),assignments=len(blocks)*32,diagnostics=len(blocks)*32,
                estimates=by_metric,ties={str(k):v for k,v in tied.items()},
                recognition={k:dict(mean=float(np.mean(v)),n=len(v)) for k,v in diagnostic.items()},
                joint_original_map=dict(joint))
    output=json.dumps(result,allow_nan=False,indent=2)+"\n"
    path=HERE/"summary.json"
    if path.exists():
        assert path.read_text()==output
    else:
        path.write_text(output)
    print(json.dumps(result["estimates"]["candidate_accuracy"],indent=2))

if __name__=="__main__":
    main()
