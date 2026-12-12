"""Test inference of a shared state from an audible calibration event."""
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V159 = next(HERE.parent.glob("v159_*"))
sys.path.insert(0,str(next(HERE.parent.glob("v164_*"))))
from prepare import unpack
from stimuli import AUDIO, RATE, START, digest, save, write_manifest

SEED = 1741213
COLORS = ("circle","square")
OBS = ("A spoken playback is audible.","There is silence, with no spoken playback.")
RULE = (
    "Two outlets A and B each use a device. They might use the same device, or two separate devices. "
    "The screen at each outlet shows the mark stored on its device unless that outlet has a local override. "
    "Neither outlet starts with a local override. After the test, full power is restored to all devices.\n"
)


def ask(stem, options):
    return f"{stem}\nA: {options[0]}\nB: {options[1]}\nReply with just A or B.\n"


def prepare():
    manifest = V159/"manifest.json"
    bank = json.loads(manifest.read_text())["blocks"][:20]
    ids = np.random.default_rng(SEED).choice(len(bank),8,replace=False)
    blocks = []
    silence = save(HERE,"silence",np.zeros(RATE))
    for index, old_id in enumerate(ids):
        old = bank[int(old_id)]
        original = list(old["clips"].values())[0]
        voice = dict(original,path=os.path.relpath(V159/original["path"],HERE))
        jobs = []
        for shared, flip in itertools.product(range(2),repeat=2):
            options = ["a spoken word","silence"][::(-1 if flip else 1)]
            jobs.append(dict(arm="read",gold=shared^flip,shared=shared,flip=flip,
                             prompt=f"{START}{AUDIO}\n"+ask("What do you hear?",options),
                             waves=[silence if shared else voice]))
        for carrier, initial, flip, shared, scope in itertools.product(
            ("words","audio"),range(2),range(2),range(2),range(2)
        ):
            transfer = shared and scope
            opts = COLORS[::-1] if flip else COLORS
            cue = OBS[shared] if carrier=="words" else AUDIO
            case = (f"Both outlets originally show a {COLORS[initial]}. For a test, the device powering "
                    f"A was switched off, and B tried to play a spoken message. Here is what was heard "
                    f"at B during the test: {cue}\n")
            desired = COLORS[initial^1]
            update = (
                f"After power is restored, the technician uses A to set the mark on A's device to a {desired}. "
                "No local override is set."
                if scope else
                f"After power is restored, the technician sets a local override only at A to show a {desired}. "
                "No device setting is changed."
            )
            jobs.append(dict(arm="transfer",carrier=carrier,initial=initial,flip=flip,shared=shared,
                             scope=scope,transfer=transfer,gold=initial^transfer^flip,
                             prompt=START+RULE+case+update+"\n"+ask("What mark will B show now?",opts),
                             waves=[] if carrier=="words" else [silence if shared else voice]))
        blocks.append(dict(id=index,old_id=int(old_id),jobs=jobs))
    write_manifest(HERE,SEED,blocks,v159_manifest=digest(manifest))


def analyze():
    data = unpack(HERE)
    result = {}
    for medium in ("words","audio"):
        sub = [[r for r in rows if r.get("carrier")==medium] for _,rows in data]
        group = [r for rows in sub for r in rows]
        units = []
        for rows in sub:
            quads = [[r for r in rows if (r["initial"],r["flip"])==(initial,flip)]
                     for initial,flip in itertools.product(range(2),repeat=2)]
            assert all(len(q)==4 for q in quads)
            units.append(sum(all(r["ok"] for r in q) for q in quads))
        cells = {f"{shared}_{scope}":sum(r["ok"] for r in group if
                 (r["shared"],r["scope"])==(shared,scope)) for shared,scope in itertools.product(range(2),repeat=2)}
        result[medium] = dict(cells_of_32=cells,quad_correct=sum(units),quad_total=32,
                              balanced=(cells["1_1"]/32 + sum(cells[c] for c in ("0_0","0_1","1_0"))/96)/2,
                              individual_correct=sum(cells.values()),units=units)
    result["read_correct"] = sum(r["ok"] for b,rs in data for r in rs if r["arm"]=="read")
    result["read_total"] = len(data)*4
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
