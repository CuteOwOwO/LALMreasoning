"""Score a source-ID intervention crossed with the carriers of the reports."""
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v159_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v164_*"))))
from prepare import unpack
from stimuli import AUDIO, START, digest, write_manifest

SEED = 1671213
POLICY = (
    "A hidden signal is one of two possible words, equally likely before any readings. "
    "Each sensor reads the signal once. Different sensors make independent errors given the signal. "
    "A sensor gives the true word at its stated accuracy, otherwise the other word. "
    "If its ID appears twice, both reports repeat its same single reading. "
    "A recording is a spoken report, and the sensor ID is given in writing.\n"
)
CARRIERS = ("TT", "TS", "ST", "SS")


def question(stem, options):
    return f"{stem}\nA: {options[0]}\nB: {options[1]}\nReply with just A or B.\n"


def generate():
    assert not (HERE / "manifest.json").exists()
    old = PARENT / "manifest.json"
    blocks = []
    for prior in json.loads(old.read_text())["blocks"][:20]:
        clips = list(prior["clips"].values())
        words = list(dict.fromkeys(c["word"] for c in clips))
        assert len(words) == 2
        # A different take is mechanically produced for the alternative word.
        refs = {}
        for word in words:
            choices = [c for c in clips if c["word"] == word]
            first = choices[0]
            second = choices[2] if len(choices) > 2 else dict(first, gain=.83)
            refs[word] = [
                dict(c, path=os.path.relpath(PARENT / c["path"], HERE)) for c in (first, second)
            ]
        jobs = []
        for w, flip in itertools.product(range(2), repeat=2):
            options = words[::(-1 if flip else 1)]
            for voice in range(2):
                jobs.append(dict(arm="read", gold=options.index(words[w]), words=words,
                                 prompt=f"{START}{AUDIO}\n"+question("Which word was spoken?",options),
                                 waves=[refs[words[w]][voice]]))
        for w, flip, order, carrier, dep in itertools.product(
            range(2),range(2),range(2),CARRIERS,("copy","independent")
        ):
            support, oppose = words[w], words[1-w]
            options = words[::(-1 if flip else 1)]
            source_ids = ["K8","K8" if dep == "copy" else "L4"]
            report_pairs = list(zip(source_ids,carrier,refs[support]))
            entries, waves = [], []
            for ident, medium, ref in report_pairs:
                value = AUDIO if medium == "S" else support
                entries.append(f"Sensor ID {ident} (80% accurate): {value}\n")
                if medium == "S":
                    waves.append(ref)
            strong = f"Sensor ID M5 (90% accurate): {oppose}\n"
            if order:
                entries.insert(0,strong)
            else:
                entries.append(strong)
            prefix = START + POLICY + "".join(entries)
            metadata = dict(carrier=carrier, dep=dep, flip=flip, order=order, support=w)
            gold = options.index(oppose if dep == "copy" else support)
            jobs.append(dict(arm="infer", gold=gold, prompt=prefix+
                             question("Which hidden signal word is more likely?",options),
                             waves=waves, **metadata))
            if order == 0 and w == 0:
                answers = ["same sensor ID","different sensor IDs"][::(-1 if flip else 1)]
                words_gold = "same sensor ID" if dep == "copy" else "different sensor IDs"
                jobs.append(dict(arm="source", gold=answers.index(words_gold), prompt=prefix+
                                 question("Do the two 80% reports have the same sensor ID?",answers),
                                 waves=waves, **metadata))
        blocks.append(dict(id=prior["id"], words=words, jobs=jobs))
    write_manifest(HERE, SEED, blocks, v159_manifest=digest(old))


def evaluate():
    blocks = unpack(HERE)
    units = []
    for block, rows in blocks:
        estimates = {}
        for carrier in CARRIERS:
            group = {(r["support"],r["order"],r["flip"],r["dep"]):r for r in rows
                     if r["arm"]=="infer" and r["carrier"]==carrier}
            keys = list(itertools.product(range(2),repeat=3))
            copy = [group[(*key,"copy")] for key in keys]
            distinct = [group[(*key,"independent")] for key in keys]
            margin_change = [(1 - 2*b["gold"]) * (b["score"] - a["score"])
                             for a, b in zip(copy, distinct)]
            estimates[carrier] = dict(copy=np.mean([r["ok"] for r in copy]),
                                      independent=np.mean([r["ok"] for r in distinct]),
                                      both=np.mean([a["ok"]*b["ok"] for a,b in zip(copy,distinct)]),
                                      shift=np.mean(margin_change),
                                      source=np.mean([r["ok"] for r in rows
                                                      if r["arm"]=="source" and r["carrier"]==carrier]))
        units.append(dict(id=block["id"], estimates=estimates,
                          read=np.mean([r["ok"] for r in rows if r["arm"]=="read"])))
    draws = np.random.default_rng(SEED).integers(0,len(units),(15000,len(units)))

    def interval(values):
        x = np.array(values)
        return [float(x.mean()),*np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()]

    overall = {c:{m:interval([u["estimates"][c][m] for u in units])
                  for m in units[0]["estimates"][c]} for c in CARRIERS}
    contrasts = {c:{m:interval([u["estimates"][c][m]-u["estimates"]["TT"][m] for u in units])
                    for m in ("copy","independent","both","shift")} for c in CARRIERS[1:]}
    result = dict(arms=overall, versus_text=contrasts,
                  read=interval([u["read"] for u in units]), units=units)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "units"},indent=2))


if __name__ == "__main__":
    {"prepare":generate,"analyze":evaluate}[sys.argv[1]]()
