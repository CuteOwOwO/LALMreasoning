"""Analyze saved v006 vectors without loading an audio model."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("sound", "text", "tts")
FIT = slice(0, 18)
CAL = slice(18, 30)
TEST = slice(30, 36)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(source):
    index = source / "features_index.jsonl"
    config = json.loads((source / "config.json").read_text())
    concepts = sorted(config["concepts"])
    data = np.empty((3, len(concepts), 36, 4096))
    has = set()
    for row in map(json.loads, index.read_text().splitlines()):
        concept, item, mode = row["sample_id"].split("_")
        i = MODES.index(mode), concepts.index(concept), int(item)
        path = Path(row["feature_path"])
        assert i not in has and sha(path) == row["feature_sha256"]
        data[i] = np.load(path)[31, 0]
        has.add(i)
    assert len(has) == 972 and np.isfinite(data).all()
    return data, concepts, config["model"]


def width(residuals):
    var = (residuals**2).mean(axis=tuple(range(residuals.ndim - 1)))
    return np.sqrt(np.maximum(var, np.median(var) * .1))


def text_region(data):
    train = data[1, :, FIT]
    centers = train.mean(axis=1)
    scale = width(train - centers[:, None])
    scores = {}
    for name, denom in (("scaled", scale), ("raw", 1)):
        score = np.stack([np.linalg.norm((data - c) / denom, axis=-1) for c in centers]).min(0)
        cal = score[1, :, CAL].max(axis=0)
        cutoff = np.sort(cal)[11]
        test = score[:, :, TEST]
        scores[name] = dict(cutoff=float(cutoff), calibration_maxima=cal.tolist(),
                            test_template_maxima=test.max(axis=1).tolist(),
                            within={m:int((test[i]<=cutoff).sum()) for i,m in enumerate(MODES)},
                            test_scores=test.tolist())
    return scores


def retrieval(data, concepts):
    rows = []
    for held in itertools.combinations(range(len(concepts)),2):
        keep = [i for i in range(len(concepts)) if i not in held]
        train = data[:, keep, FIT]
        mean = train.mean(axis=(1,2))[:,None,None,:]
        scale = width(train-train.mean(axis=2, keepdims=True))
        targets = data[:,list(held),TEST]
        for method, z in (("raw",targets),("centered",targets-mean),("scaled",(targets-mean)/scale)):
            for i in (0,2):
                query = z[i]
                ref = z[1]
                # Each template has the same candidate wording for both classes.
                same = np.linalg.norm(query-ref,axis=-1)
                cross = np.linalg.norm(query-ref[::-1],axis=-1)
                bank = np.linalg.norm(query[:,:,None,None]-ref[None,None,:,:],axis=-1)
                bank_correct = np.argmin(bank.min(axis=3),axis=2) == np.arange(2)[:,None]
                rows.append(dict(held=[concepts[j] for j in held],mode=MODES[i],method=method,
                                 hits=(same<cross).tolist(),bank_hits=bank_correct.tolist(),
                                 assignment=(same.sum(0)<cross.sum(0)).tolist(),
                                 correct_distance=same.tolist(),wrong_distance=cross.tolist()))
    summary = {}
    for method in ("raw","centered","scaled"):
        summary[method] = {}
        for mode in ("sound","tts"):
            group=[r for r in rows if r["method"]==method and r["mode"]==mode]
            summary[method][mode] = {k:int(np.sum([r[k] for r in group])) for k in ("hits","bank_hits","assignment")}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=next(HERE.parent.glob("v006_*")))
    args = parser.parse_args()
    data, concepts, model = load(args.source)
    region = text_region(data)
    rows, metrics = retrieval(data, concepts)
    out = dict(model=model,concepts=concepts,numpy=np.__version__,region=region,
               retrieval=metrics,hashes={p.name:sha(p) for p in
                [args.source/"features_index.jsonl",args.source/"config.json",HERE/"protocol.md",Path(__file__)]})
    for name, obj in (("matches.json",rows),("summary.json",out)):
        with (HERE/name).open("x") as f:
            json.dump(obj,f,indent=2)
            f.write("\n")
    print(json.dumps(dict(coverage={k:v["within"] for k,v in region.items()},retrieval=metrics),indent=2))


if __name__ == "__main__":
    main()
