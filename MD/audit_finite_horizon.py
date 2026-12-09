"""Check the saved campaign, rule construction, and its exact invariances."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/"experiments"


def folder(version):
    return next(ROOT.glob(version+"_*"))


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_records(root, expected):
    manifest=load(root/"complete.json")["records"]
    assert len(manifest)==expected
    assert {p.name for p in (root/"records").glob("*.json")}==set(manifest)
    for name,digest in manifest.items():
        assert sha(root/"records"/name)==digest
    return manifest


def verify_programs(root, programs, per_rule):
    bank=load(root/"queries.json")
    decisions=[]
    for key in ("0","1","2","3"):
        q=bank[key]
        direct=[row for row in q if row.get("family")=="direct"]
        assert len(direct)==programs*4*2*per_rule
        for r in direct:
            if r.get("inverse",0):
                continue
            mate=next(z for z in direct if z["ep"]==r["ep"] and z["depth"]==r["depth"]
                      and z["swap"]!=r["swap"] and not z.get("inverse",0))
            assert all(a^mate["gold"][label]==1 for label,a in r["gold"].items())
            assign={a:s^(sum(r["flips"])%2) for a,s in r["start"].items()}
            assert assign==r["gold"] and len(set(assign.values()))==2
        decisions.extend(direct)
    return len(decisions)


def main():
    counts={}
    for version,count,rule,factor in (("v046",457,4,1),("v051",312,3,2)):
        root=folder(version)
        manifest=verify_records(root,count)
        count_tasks=verify_programs(root,rule,factor)
        natural=[n for n in manifest if n.split("_")[-1].removesuffix(".json") in ("sound","text","tts")]
        counts[version]=dict(records=count,natural=len(natural),unique_query_templates=count_tasks,
                             complete_sha=sha(root/"complete.json"))
    counts["v050"]=len(verify_records(folder("v050"),96))
    for v in ("v054","v056"):
        counts[v]={f"block_{l}":len(verify_records(folder(v)/f"block_{l}",24)) for l in (12,24)}
    report=load(folder("v046")/"summary.json")
    for r in report["modes"].values():
        assert np.ptp(r["values"]["transport_mass"])<1e-12
    kernels=load(folder("v053")/"summary.json")["kernels"]
    for s in ("dev","test"):
        assert np.allclose(np.asarray(kernels[s]["kernels"]).sum(axis=-1),1)
    fingerprint=load(folder("v057")/"summary.json")
    h=np.asarray(fingerprint["matrix"])
    assert np.array_equal(h@h.T,8*np.eye(8))
    for r in fingerprint["schemes"].values():
        arr=np.asarray(r["probabilities"])
        assert np.allclose(arr.sum(axis=-1),1) and np.min(arr)>=0
    stats=dict(counts=counts,all_hashes_verified=True,exact_transport_invariance=True,
               balanced_counterfactual_rules=True,eight_class_reward_basis=True)
    (HERE/"finite_horizon_audit_20261210.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats)
if __name__=="__main__":
    main()
