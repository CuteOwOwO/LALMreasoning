"""Score the two components of the v175 causal question separately."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v175_*"))
sys.path.insert(0,str(next(HERE.parent.glob("v174_*"))))
import run as parent

SEED = 1761213


def prepare():
    old = PARENT/"manifest.json"
    blocks = json.loads(old.read_text())["blocks"]
    for block in blocks:
        jobs = []
        for j in block["jobs"]:
            if j["arm"]!="transfer":
                continue
            prefix, tail = j["prompt"].split("After power is restored, the technician",1)
            options = ["separate devices","the same device"][::(-1 if j["flip"] else 1)]
            if j["scope"]==0:
                waves = [dict(w,path=os.path.relpath(PARENT/w["path"],HERE)) for w in j["waves"]]
                jobs.append(dict(j, arm="identify", prompt=prefix+
                                 parent.ask("Do outlets A and B use separate devices or the same device?",options),
                                 waves=waves,gold=j["shared"]^j["flip"]))
            if j["carrier"]=="words":
                relation = "A and B use the same device." if j["shared"] else "A and B use separate devices."
                setup = (parent.START + parent.RULE + relation +
                         f" Both outlets originally show a {parent.COLORS[j['initial']]}.\n")
                jobs.append(dict(j,arm="known",prompt=setup+"After power is restored, the technician"+tail))
        block["jobs"] = jobs
    parent.write_manifest(HERE,SEED,blocks,v175_manifest=parent.digest(old))


def analyze():
    data = parent.unpack(HERE)
    result = {}
    for arm, carrier in (("identify","words"),("identify","audio"),("known","words")):
        group = [r for _,rows in data for r in rows if (r["arm"],r["carrier"])==(arm,carrier)]
        controls = {f"{i}_{j}":[r for r in group if (r["shared"],r["scope"])==(i,j)]
                    for i in (0,1) for j in (0,1)}
        result[f"{arm}_{carrier}"] = dict(correct=sum(r["ok"] for r in group),total=len(group),
                                          unique=len({r["prompt"] for r in group}),
                                          cells={k:[sum(r["ok"] for r in g),len(g)] for k,g in controls.items() if g})
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
