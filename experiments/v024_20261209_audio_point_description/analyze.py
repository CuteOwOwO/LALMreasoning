"""Four-point distances and prospective evaluation of frozen point descriptions."""
import itertools
import json
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
from decode import ANIMALS,Decoder,HERE,V6,rows,sha


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n")


def quartets(z):
    result={}
    details=[]
    for metric in ("euclidean","cosine"):
        wins=Counter()
        first=None
        farthest=None
        for i in range(30,36):
            for a,b in itertools.combinations(ANIMALS,2):
                ids=[f"{c}_{i:02d}_{m}" for c,m in [(a,"text"),(a,"sound"),(b,"text"),(b,"sound")]]
                v=np.stack([z[k] for k in ids])
                ds=cdist(v,v,metric=metric)
                edges=ds[np.triu_indices(4,1)]
                record=dict(metric=metric,ids=ids,edges=edges.tolist())
                details.append(record)
                if first is None:first=record
                wins["quartets"]+=1
                wins["matched_assignment_shorter"]+=int(ds[0,1]+ds[2,3]<ds[0,3]+ds[2,1])
                quart_max=False
                for t,s,bt,bs in [(0,1,2,3),(2,3,0,1)]:
                    d=ds[t,s]
                    wins["ordered"]+=1
                    wins["farther_than_other_text"]+=int(d>ds[t,bt])
                    wins["farther_than_other_sound_from_text"]+=int(d>ds[t,bs])
                    wins["farther_than_other_text_from_sound"]+=int(d>ds[s,bt])
                    wins["farther_than_other_sound_from_sound"]+=int(d>ds[s,bs])
                    ismax=(d==edges.max() and sum(edges==d)==1)
                    wins["strict_max"]+=int(ismax)
                    if ismax and farthest is None:farthest=dict(record,matching_edge=[ids[t],ids[s]])
                    quart_max |= ismax
                wins["either_match_strict_max"]+=int(quart_max)
        result[metric]=dict(counts=dict(wins),first=first,farthest=farthest)
    write(HERE/"quartets.json",details)
    return result


def main():
    assert not (HERE/"summary.json").exists()
    v6=rows(V6/"manifest.jsonl")
    features={r["sample_id"]:r for r in rows(V6/"features_index.jsonl")}
    z={}
    for k,f in features.items():
        assert sha(f["feature_path"])==f["feature_sha256"]
        z[k]=np.load(f["feature_path"],mmap_mode="r")[31,0].astype("float64")
    result={"geometry":quartets(z)}
    decoder=Decoder()
    old_test=[r for r in v6 if r["split"]=="test"]
    hits=Counter()
    for row in old_test:
        pred=decoder.read(z[row["sample_id"]])
        for field,truth in [("animal","concept"),("source","modality")]:
            hits[field]+=int(pred[field]==row[truth])
    result["archive_test"]=dict(n=len(old_test),**hits)
    lib=[r for r in v6 if r["split"]=="train"]
    bank=np.stack([z[r["sample_id"]] for r in lib])
    txt=np.array([r["modality"]=="text" for r in lib])
    classes=np.array([r["concept"] for r in lib])
    seen={v.astype("float16").tobytes() for v in z.values()}
    runtime=json.loads((HERE/"runtime.json").read_text())
    pred_rows=[]
    for r in json.loads((HERE/"manifest.json").read_text()):
        path=HERE/"points"/(r["id"]+".npy")
        assert sha(path)==runtime["point_sha"][path.name]
        vec=np.load(path)
        if r["kind"]=="parity":
            assert np.array_equal(vec,z[r["id"]])
        pred=decoder.read(vec)
        ds=np.linalg.norm(bank-vec,axis=1)
        pred_rows.append(dict(id=r["id"],kind=r["kind"],gold=r["gold"],**pred,
            nn_all=classes[ds.argmin()],nn_text=classes[txt][ds[txt].argmin()],
            identical_old_vector=vec.tobytes() in seen))
    write(HERE/"predictions.json",pred_rows)
    new=[r for r in pred_rows if r["kind"]=="new"]
    def score(records):
        return dict(n=len(records),animal=sum(r["animal"]==r["gold"] for r in records),
            source=sum(r["source"]=="sound" for r in records),
            both=sum(r["source"]=="sound" and r["animal"]==r["gold"] for r in records),
            nn_all=sum(r["nn_all"]==r["gold"] for r in records),nn_text=sum(r["nn_text"]==r["gold"] for r in records))
    result.update(new=score(new),exact_old=sum(r["identical_old_vector"] for r in new),
        by_animal={c:score([r for r in new if r["gold"]==c]) for c in ANIMALS},
        synthetic=[{k:r[k] for k in ("id","animal","source")} for r in pred_rows if r["kind"]=="synthetic"],
        parity=sum(r["kind"]=="parity" for r in pred_rows),hashes={str(p):sha(p) for p in
        [HERE/"decode.py",HERE/"analyze.py",V6/"features_index.jsonl",V6/"analysis/selected_probe_exports.json"]})
    write(HERE/"summary.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
