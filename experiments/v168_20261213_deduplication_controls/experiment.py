"""Cross a report's carrier with its role when the original reading is already text."""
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

SEED = 1681213
ROLES = {
    "copy": "Sensor K8 (2 points if new; repeated reading): ",
    "new": "Sensor L4 (2 points if new; independent reading): ",
    "demo": "Demo L4 (0 points; unrelated calibration): ",
}
RULE = (
    "Decide which word has the higher score. The printed sensor readings are exact. "
    "Read a recording as the word it contains. Give 2 points for each distinct 2-point sensor, "
    "3 points for the 3-point sensor. Repeated readings of the same sensor are counted only once. "
    "A demo is unrelated and gives no points.\n"
)


def ask(stem, options):
    return f"{stem}\nA: {options[0]}\nB: {options[1]}\nReply with just A or B.\n"


def prepare():
    source = PARENT/"manifest.json"
    blocks = []
    for old in json.loads(source.read_text())["blocks"][9:20]:
        clips = list(old["clips"].values())
        words = list(dict.fromkeys(c["word"] for c in clips))
        jobs = []
        for support, flip, strong_last in itertools.product(range(2), repeat=3):
            yes, no = words[support], words[1-support]
            options = words[::-1] if flip else words
            ref = next(c for c in clips if c["word"] == yes)
            ref = dict(ref, path=os.path.relpath(PARENT/ref["path"],HERE))
            weak = f"Sensor K8 (2 points; original reading): {yes}\n"
            strong = f"Sensor M5 (3 points; original reading): {no}\n"
            cases = [("single","text"), *itertools.product(ROLES,("text","speech"))]
            for role, medium in cases:
                extra, waves = "", []
                if role != "single":
                    extra = ROLES[role] + (AUDIO if medium == "speech" else yes) + "\n"
                    waves = [ref] if medium == "speech" else []
                reports = weak + extra + strong if strong_last else strong + weak + extra
                prefix = START + RULE + reports
                metadata = dict(role=role, medium=medium, support=support, flip=flip, last=strong_last)
                jobs.append(dict(arm="infer", gold=options.index(yes if role=="new" else no),
                                 support_option=options.index(yes), prompt=prefix+
                                 ask("Which word has the higher score?",options),waves=waves,**metadata))
                if medium == "speech":
                    answer_opts = ["0 points", "2 points"]
                    if flip:
                        answer_opts.reverse()
                    jobs.append(dict(arm="role", gold=answer_opts.index("2 points" if role=="new" else "0 points"),
                                     prompt=prefix+ask("How many extra points does the recording add?",answer_opts),
                                     waves=waves,**metadata))
        blocks.append(dict(id=len(blocks),source_block=old["id"],words=words,jobs=jobs))
    write_manifest(HERE,SEED,blocks,v159_manifest=digest(source))


def analyze():
    units = []
    for b, rows in unpack(HERE):
        scores = {}
        for role, medium in dict.fromkeys((r["role"],r["medium"]) for r in rows):
            key = f"{role}_{medium}"
            group = [r for r in rows if (r["role"],r["medium"],r["arm"])==(role,medium,"infer")]
            assert len(group)==8
            scores[key] = dict(acc=np.mean([r["ok"] for r in group]),
                               margin=np.mean([(1-2*r["support_option"])*r["score"] for r in group]))
            if medium == "speech":
                scores[key]["role"] = np.mean([r["ok"] for r in rows if r["role"]==role and r["arm"]=="role"])
        units.append(scores)
    boot = np.random.default_rng(SEED).integers(0,len(units),(15000,len(units)))

    def interval(x):
        x = np.array(x)
        return [x.mean(),*np.quantile(x[boot].mean(axis=1),[.025,.975])]

    arms = {key:{m:interval([u[key][m] for u in units]) for m in unique} for key,unique in units[0].items()}
    interactions = {}
    for measure in ("margin","acc"):
        interactions[measure] = interval([
            (u["copy_speech"][measure]-u["copy_text"][measure])
            -(u["demo_speech"][measure]-u["demo_text"][measure]) for u in units
        ])
    data = dict(arms=arms,interactions=interactions,units=units)
    (HERE/"results.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(dict(arms=arms,interactions=interactions),indent=2))


if __name__ == "__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
