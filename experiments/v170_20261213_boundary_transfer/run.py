"""Test arbitrary grouping as interference in a different, source-binding task."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BANK = next(HERE.parent.glob("v159_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import AUDIO, START, digest, write_manifest

SEED = 1701213
WORDS = ["down", "left", "right", "up"]
GROUPS = ["silver", "copper"]
ROOMS = ["West room", "East room"]


def table(groups, flip):
    entries = "\n".join(f"{w}: {GROUPS[groups[w] ^ flip]}" for w in WORDS)
    return f"An earlier sorting lesson assigned each command to a group.\n{entries}\n"


def answers(question, labels, flip):
    return f"{question}\nA: {labels[flip]}\nB: {labels[1-flip]}\nReply with just A or B.\n"


def prepare():
    source = BANK / "manifest.json"
    bank = json.loads(source.read_text())["blocks"][:20]
    rng = np.random.default_rng(SEED)
    selected = rng.choice(len(bank), 8, replace=False).tolist()
    blocks = []
    for idx, original in enumerate(selected):
        clips = bank[original]["clips"]
        keys = [key for key in clips if key.startswith(f"{original}_0_") and key.endswith("_0")]
        assert len(keys) == 2
        w = [clips[k]["word"] for k in keys]
        assert len(set(w)) == 2 and clips[keys[0]]["speaker"] == clips[keys[1]]["speaker"]
        refs = []
        for key in keys:
            ref = clips[key]
            path = BANK / ref["path"]
            assert digest(path) == ref["sha"]
            refs.append(dict(path=f"../{BANK.name}/{ref['path']}", sha=ref["sha"]))
        others = sorted(set(WORDS) - set(w))
        worlds = dict(together=dict(zip(w+others,[0,0,1,1])),
                      apart=dict(zip(w+others,[0,1,0,1])))
        jobs = []
        for kind, group in worlds.items():
            for flip, target in itertools.product(range(2), repeat=2):
                question = f"{AUDIO}\nWhich group is this spoken command in?"
                prompt = START + table(group,flip) + answers(question,GROUPS,0)
                jobs.append(dict(arm="class",world=kind,flip=flip,target=target,
                                 gold=group[w[target]] ^ flip,prompt=prompt,waves=[refs[target]]))
        for kind in ("baseline","together","apart"):
            for flip, order, target in itertools.product(range(2), repeat=3):
                lesson = "" if kind == "baseline" else table(worlds[kind],flip)
                prefix = (f"{START}{lesson}Playback log for two separate rooms:\n"
                          f"{ROOMS[0]}: {AUDIO}\n{ROOMS[1]}: {AUDIO}\n")
                prompt = prefix + answers(f"Which room played the word '{w[target]}'?", ROOMS, flip)
                jobs.append(dict(arm="source",world=kind,flip=flip,order=order,target=target,
                                 gold=order ^ target ^ flip,prompt=prompt,waves=[refs[order],refs[1-order]]))
        blocks.append(dict(id=idx,original=original,speaker=clips[keys[0]]["speaker"],words=w,jobs=jobs))
    assert len({b["speaker"] for b in blocks}) == len(blocks)
    write_manifest(HERE,SEED,blocks,source_sha=digest(source))


def analyze():
    import collections
    import statistics
    m = HERE/"manifest.json"
    blocks=json.loads(m.read_text())["blocks"]
    groups=collections.defaultdict(list)
    sample=[]
    for b in blocks:
        pred=json.loads((HERE/"omni"/f"{b['id']:03}.json").read_text())
        assert pred["manifest"]==digest(m) and len(b["jobs"])==len(pred["rows"])
        margins=collections.defaultdict(list)
        for j,r in zip(b["jobs"],pred["rows"]):
            key=j["arm"]+"_"+j["world"]
            signed=(r["logits"][0]-r["logits"][1])*(1-2*j["gold"])
            groups[key].append(dict(correct=int(int(r["logits"][1]>r["logits"][0])==j["gold"]),
                                    margin=signed, gold_room=j.get("order",0)^j["target"],
                                    top_allowed=r["top"].strip() in ("A","B")))
            margins[key].append(signed)
        # Two balanced targets in each cell; twice the mean signed margin is the target-swap gap.
        sample.append(dict(id=b["id"],delta=2*(statistics.mean(margins["source_apart"])-
                                              statistics.mean(margins["source_together"]))))
    results={}
    for k,rs in groups.items():
        results[k]=dict(n=len(rs),correct=sum(r["correct"] for r in rs),
                        mean_signed_margin=statistics.mean(r["margin"] for r in rs),
                        valid_vocab_count=sum(r["top_allowed"] for r in rs))
        if k.startswith("source"):
            results[k]["room_accuracy"]=[statistics.mean(r["correct"] for r in rs if r["gold_room"]==i) for i in range(2)]
    out=dict(groups=results,paired_deltas=sample,positive=sum(s["delta"]>0 for s in sample))
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
if __name__=="__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
