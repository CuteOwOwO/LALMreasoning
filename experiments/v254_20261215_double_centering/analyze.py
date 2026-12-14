"""Speaker-separated factorial score analysis."""
from collections import defaultdict
from pathlib import Path
import itertools
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
SEED=2541215


def read(path, condition, labels="ABCD"):
    groups=defaultdict(dict)
    translation=str.maketrans(labels,"ABCD")
    for line in path.open():
        row=json.loads(line)
        if row["condition"]!=condition:
            continue
        group=groups[row["speaker"],row["reversed"]]
        key=(row["position"],row["mapping"].translate(translation))
        assert key not in group
        group[key]=row
    speakers=list(dict.fromkeys(s for s,_ in groups))
    rules=sorted({m for group in groups.values() for _,m in group})
    assert all(len(v)==4*len(rules) for v in groups.values())
    rows=[[[groups[sp,order][p,r] for r in rules] for p in range(4)]
          for sp,order in itertools.product(speakers,(False,True))]
    scores=np.array([[[row["logits"] for row in items] for items in block] for block in rows],dtype=np.float32)
    native=np.array([[[row["top"]==row["correct"] for row in items] for items in block] for block in rows])
    truth=np.array([[ord(rule[p])-65 for rule in rules] for p in range(4)])
    assert all(row["correct"].translate(translation)==chr(65+truth[p,r])
               for block in rows for p,items in enumerate(block) for r,row in enumerate(items))
    return speakers,rules,scores,native,truth


def split_rules(rules):
    anchor=np.array([r in ("ABCD","BCDA","CDAB","DABC") for r in rules])
    deranged=np.array([all(a!=b for a,b in zip("ABCD",r,strict=True)) for r in rules])
    assert anchor.sum()==4
    return anchor,deranged


def center(scores, train, test, anchor):
    rule=scores[train].mean(axis=(0,1),keepdims=True)
    over_rules=scores[test][:,:,anchor].mean(axis=2,keepdims=True)
    return scores[test]-over_rules-(rule-rule[:,:,anchor].mean(axis=2,keepdims=True))


def results(scores, truth, test_mask, correct=None):
    winner=scores.argmax(axis=-1)
    hit=winner==truth if correct is None else correct
    hit=hit[:,:,test_mask]
    return dict(correct=int(hit.sum()),total=int(hit.size),by_position=hit.sum(axis=(0,2)).tolist(),
                speaker_rates=hit.reshape(-1,2,4,hit.shape[-1]).mean(axis=(1,2,3)).tolist(),
                ties=int((np.sum(scores==scores.max(axis=-1,keepdims=True),axis=-1)[:,:,test_mask]>1).sum()))


def audit(data):
    speakers,rules,scores,native,truth=data
    anchors,deranged=split_rules(rules)
    ids=np.arange(len(scores))
    clip=scores.mean(axis=2,keepdims=True)
    debiased=np.zeros_like(scores)
    rule_only=np.zeros_like(scores)
    for s in range(len(speakers)):
        test=ids[2*s:2*s+2]
        train=ids[~np.isin(ids,test)]
        debiased[test]=center(scores,train,test,np.ones(len(rules),bool))
        r=scores[train].mean(axis=(0,1),keepdims=True)
        rule_only[test]=scores[test]-(r-r.mean(axis=2,keepdims=True))
    all_rules=dict(native=results(scores,truth,deranged,native),restricted=results(scores,truth,deranged),
                   audio_only=results(scores-clip,truth,deranged),rule_only=results(rule_only,truth,deranged),
                   both=results(debiased,truth,deranged),identity=results(debiased,truth,np.array(rules)=="ABCD"))
    cutoff=8 if len(speakers)>8 else 4
    cal, test=ids[:2*cutoff],ids[2*cutoff:]
    strict=center(scores,cal,test,anchors)
    return dict(speakers=speakers, same_clip_all_rules=all_rules,
                heldout=dict(raw=results(scores[test],truth,deranged&~anchors,native[test]),
                    restricted=results(scores[test],truth,deranged&~anchors),
                    both=results(strict,truth,deranged&~anchors)))


if __name__=="__main__":
    series={}
    paths=list(ROOT.parent.glob("v249_*/*/*/scores.jsonl"))+list(ROOT.parent.glob("v253_*/????-????/scores.jsonl"))
    for path in sorted(paths):
        variant=path.parent.name
        labels=variant.split("-")[0] if path.parent.parent.name.startswith("v253") else "ABCD"
        for condition in ("audio","text"):
            data=read(path,condition,labels)
            if data[0]:
                series[f"{path.parent.parent.name}/{variant}/{condition}"]=audit(data)
    print(json.dumps(series,indent=2))
