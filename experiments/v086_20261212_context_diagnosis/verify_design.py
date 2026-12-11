"""Verify frozen jobs without invoking a model."""
from pathlib import Path
from collections import Counter
import json

from prepare import ROOT, V85, V84, V81, DESCRIPTIONS, NAMES, START, INTRO, AUDIO, FILLER

def verify():
    old=json.loads((V85/"manifest.json").read_text())["blocks"]
    v81={r["id"]:r for r in json.loads((V81/"manifest.json").read_text())}
    v84_sources=set()
    for p in V84.glob("block_*.json"):
        b=json.loads(p.read_text())
        v84_sources.update(x["source"] for x in b["examples"]+b["targets"])
    v85_sources={r["source"] for b in old for r in b["examples"]+b["targets"]}
    for v in range(86,91):
        d=next(ROOT.glob(f"v{v:03}_*"))
        blocks=json.loads((d/"jobs.json").read_text())["blocks"]
        seen=set()
        for b in blocks:
            assert len({j["source"] for j in b["examples"]+b["targets"]})==len(b["examples"]+b["targets"])
            assert all(v81[r["id"]]==r for r in b["examples"]+b["targets"])
            counter=Counter()
            for j in b["jobs"]:
                assert j["prefix"].count(AUDIO)==len(j["waves"])
                assert len(set(j["labels"]))==len(j["labels"])
                assert j["gold"] is None or 0<=j["gold"]<len(j["labels"])
                counter[j.get("kind","assignment")]+=1
                if v==86:
                    base=old[b["id"]]
                    names=NAMES[:2][::1-2*j["inv"]]
                    pair=(0,1)[::1-2*j["order"]]
                    as_text=lambda r: DESCRIPTIONS[r["category"]] if j["rules"]=="text" else AUDIO
                    supports="".join(f"Example {i+1}: {as_text(base['examples'][k])}\nReviewer: {names[k]}\n"
                                    for i,k in enumerate(pair))
                    target=base["targets"][j["t"]]
                    text=target["phrase"] if j["query"]=="text" else AUDIO
                    assert j["prefix"]==START+INTRO+supports+f"Target: {text}\n"
                    expected=([base["examples"][k] for k in pair] if j["rules"]=="sound" else [])
                    if j["query"]=="sound":
                        expected.append(target)
                    assert [x["path"] for x in j["waves"]]==[x["paths"]["sound"] for x in expected]
                elif v==89:
                    assert j["prefix"].count(FILLER)==int(j["setting"]!="none")
            if v==89:
                for r in b["targets"]:
                    assert r["source"] not in v84_sources|v85_sources|seen
                    seen.add(r["source"])
            if v==86:
                assert list(counter.values())==[32]*5
        print(v,len(blocks),sum(len(b["jobs"]) for b in blocks),"verified")

if __name__=="__main__":
    verify()
