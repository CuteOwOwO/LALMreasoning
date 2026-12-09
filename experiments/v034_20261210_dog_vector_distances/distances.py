import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = next(HERE.parent.glob("v006_*"))
MATCHES = next(HERE.parent.glob("v033_*/matching.json"))
INDEX = V6 / "features_index.jsonl"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


features = {}
for row in map(json.loads, INDEX.read_text().splitlines()):
    animal, item, mode = row["sample_id"].split("_")
    if int(item) >= 32 or not (animal == "dog" or (animal, mode) == ("cow", "sound")):
        continue
    path = Path(row["feature_path"])
    assert digest(path) == row["feature_sha256"]
    features[row["sample_id"]] = np.load(path)[31, 0].astype(np.float64)
assert len(features) == 128 and all(x.shape == (4096,) for x in features.values())

keys = sorted(features)
x = np.stack([features[k] for k in keys])
norm = np.linalg.norm(x, axis=1)
cos = (x / norm[:, None]) @ (x / norm[:, None]).T
groups = {m: [f"dog_{i:02d}_{m}" for i in range(32)] for m in ("sound", "text", "tts")}
out = {"numpy": np.__version__, "hashes": {p.name: digest(p) for p in (INDEX, MATCHES, Path(__file__))}}
matched = [(a, b) for _, a, b in json.loads(MATCHES.read_text())["sound_text"]["edges"]]
assert len(matched) == 14
for metric in ("euclidean", "cosine_distance"):
    def distance(a, b):
        if metric == "euclidean":
            return np.linalg.norm(features[a] - features[b])
        return 1 - cos[keys.index(a), keys.index(b)]

    pairs = {m: list(itertools.combinations(ids, 2)) for m, ids in groups.items()}
    for a, b in itertools.combinations(groups, 2):
        pairs[a + "_" + b] = list(zip(groups[a], groups[b]))
    pairs["confidence_matched_sound_text"] = matched
    summary = {}
    for name, edges in pairs.items():
        d = [distance(a,b) for a,b in edges]
        summary[name] = dict(n=len(d), median=float(np.median(d)))
    closer = []
    cows = []
    for i, (s,t) in enumerate(zip(groups["sound"], groups["text"])):
        ref = distance(s,t)
        closer.append(sum(bool(distance(s,other)<ref) for other in groups["sound"] if other!=s))
        cows.append(bool(distance(s,f"cow_{i:02d}_sound")<ref))
    out[metric] = dict(groups=summary, nearer_dog_sounds=closer, nearer_cow_sounds=sum(cows))
(HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
for name in ("euclidean","cosine_distance"):
    result=out[name]
    print(name,result["groups"],"minimum closer dog sounds",min(result["nearer_dog_sounds"]),"closer cow sounds",result["nearer_cow_sounds"])
