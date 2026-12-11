"""Freeze the exact prompts and media references before running any new model question."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V85 = next(ROOT.glob("v085_*"))
V84 = next(ROOT.glob("v084_*"))
V81 = next(ROOT.glob("v081_*"))
sys.path.insert(0, str(V84))
from recognition_audit import old_signature, match
from common import DESCRIPTIONS

SEED = 861212
NAMES = ("David", "Ben", "Kate", "Steve")
MODES = ("text", "sound")
AUDIO = "<|audio_bos|><|AUDIO|><|audio_eos|>"
START = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
INTRO = "Assign each target to the same reviewer as the example of the same event category. Use only the current assignments.\n"
FILLER = ("Background note. A rectangle has four corners. A triangle has three sides. "
          "A circle can be drawn on a sheet of paper. The page can be folded in half.\n") * 4
ALIASES = {
    "door_wood_knock": "a series of taps on a wooden entrance",
    "coughing": "a person repeatedly clearing their airway with sharp expulsions",
    "keyboard_typing": "fingers pressing keys to enter characters",
    "toilet_flush": "a lavatory bowl emptying and refilling",
    "dog": "a canine making sharp woof sounds",
    "laughing": "a person chuckling with amusement",
    "sneezing": "a person making an involuntary achoo sound",
    "glass_breaking": "a brittle windowpane shattering",
    "thunderstorm": "the low rolling boom after lightning",
    "car_horn": "a vehicle giving a warning blast",
    "frog": "an amphibian making ribbit sounds",
    "sea_waves": "surf rolling in and crashing on the shore",
    "cat": "a feline making repeated mew sounds",
    "crackling_fire": "flames making little popping noises",
    "rain": "a shower of precipitation hitting the ground",
    "water_drops": "individual droplets falling one by one",
    "clapping": "hands striking together in applause",
    "crying_baby": "an infant wailing in distress",
    "snoring": "noisy breathing from a sleeping person",
    "chirping_birds": "short calls from songbirds",
    "cow": "a bovine making a low moo sound",
    "sheep": "a woolly farm animal making a baa sound",
}


def targets_by_pair(blocks):
    result = defaultdict(lambda: ([], []))
    for b in blocks:
        for index, target in enumerate(b["targets"]):
            result[b["pair"]][index].append(target)
    return result


def build(examples, names, order, target, rules, query, padding="none", paraphrase=False):
    waves = []
    def render(row, mode, target_slot=False):
        if mode != "text":
            waves.append(dict(path=row["paths"]["sound"], sha=row["sha"]["sound"], mode=mode))
            return AUDIO
        if target_slot:
            return row["phrase"]
        descriptions = ALIASES if paraphrase else DESCRIPTIONS
        return descriptions[row["category"]]
    rows = [f"Example {pos + 1}: {render(examples[idx], rules)}\nReviewer: {names[idx]}\n"
            for pos, idx in enumerate(order)]
    if padding != "none":
        rows.insert({"before": 0, "between": 1, "after": len(rows)}[padding], FILLER)
    prefix = START + INTRO + "".join(rows) + f"Target: {render(target, query, True)}\n"
    return prefix, waves


def assignment(options):
    return f"Which reviewer is assigned to the target? Reply with just {', '.join(options[:-1])} or {options[-1]}."


def make_job(prefix, waves, question, labels, gold, **meta):
    return dict(prefix=prefix, waves=waves, question=question, labels=list(labels), gold=gold, **meta)


def diagnostic(blocks):
    for i,b in enumerate(blocks):
        jobs=[]
        for t, order_bit, inv, rules, query in product(range(2),range(2),range(2),MODES,MODES):
            target=b["targets"][t]
            order=(0,1)[::1-2*order_bit]
            names=NAMES[:2][::1-2*inv]
            prefix,waves=build(b["examples"],names,order,target,rules,query)
            meta=dict(t=t, order=order_bit, inv=inv, rules=rules, query=query, position=order.index(t))
            descriptions=[DESCRIPTIONS[r["category"]] for r in b["examples"]]
            for reverse in range(2):
                a,b_desc=descriptions[::1-2*reverse]
                jobs.append(make_job(prefix,waves,f"What event is in Target? A: {a}. B: {b_desc}. Reply with just A or B.",
                            "AB",t^reverse,kind=f"recognition{reverse}",**meta))
            jobs.append(make_job(prefix,waves,"Which example represents the same event category as Target? Reply with just 1 or 2.",
                                  "12",order.index(t),kind="row",**meta))
            for pos,idx in enumerate(order):
                jobs.append(make_job(prefix,waves,f"Which reviewer is listed for Example {pos+1}? Reply with just David or Ben.",
                                     NAMES[:2],NAMES.index(names[idx]),kind=f"name{pos}",**meta))
        yield dict(id=i, pair=b["pair"],targets=b["targets"],examples=b["examples"], jobs=jobs)


def neutral(examples, queries):
    for pair,ex in examples.items():
        jobs=[]
        ts=[x[0] for x in queries[pair]]
        for t,order_bit,inv,reverse,mode in product(range(2),range(2),range(2),range(2),("sound","silence")):
            order=(0,1)[::1-2*order_bit]
            names=NAMES[:2][::1-2*inv]
            options=NAMES[:2][::1-2*reverse]
            prefix,waves=build(ex,names,order,ts[t],"text",mode)
            jobs.append(make_job(prefix,waves,assignment(options),NAMES[:2],
                NAMES.index(names[t]) if mode=="sound" else None,
                t=t, order=order_bit, inv=inv, reverse=reverse, query=mode,
                last=NAMES.index(names[order[-1]]), last_option=NAMES.index(options[-1])))
        yield dict(id=pair,pair=pair,targets=ts,examples=ex,jobs=jobs)


def four_rows(examples, queries):
    for group in range(5):
        parents=(group*2,group*2+1)
        ex=sum((examples[p] for p in parents),[])
        ts=[x[0] for p in parents for x in queries[p]]
        jobs=[]
        for t,rotation,scheme,option_rotation,query in product(range(4),range(4),range(2),(0,2),MODES):
            ring=tuple(range(4))[::1-2*scheme]
            order=ring[rotation:]+ring[:rotation]
            names=NAMES[scheme:]+NAMES[:scheme]
            options=NAMES[option_rotation:]+NAMES[:option_rotation]
            p,w=build(ex,names,order,ts[t],"text",query)
            jobs.append(make_job(p,w,assignment(options),NAMES,NAMES.index(names[t]),
                                 t=t, position=order.index(t), order=order,
                                 names_by_row=[NAMES.index(names[z]) for z in order],query=query,n=4))
            # Keep the v085 parent classes and their assignments. Remove duplicate ablations.
            parent=t//2
            keep=(2*parent,2*parent+1)
            small_order=[keep.index(z) for z in order if z in keep]
            small_names=tuple(names[z] for z in keep)
            small_options=tuple(x for x in options if x in small_names)
            p,w=build([ex[z] for z in keep],small_names,small_order,ts[t],"text",query)
            row=make_job(p,w,assignment(small_options),small_names,t%2,
                         t=t,position=small_order.index(t%2),order=small_order,
                         names_by_row=small_order,query=query,n=2)
            if row not in jobs:
                jobs.append(row)
        yield dict(id=group,pair=group,targets=ts,examples=ex,jobs=jobs)


def paired_jobs(ident,pair,examples,targets,settings):
    jobs=[]
    for t,order_bit,inv,query,setting in product(range(len(targets)),range(2),range(2),MODES,settings):
        order=(0,1)[::1-2*order_bit]
        names=NAMES[:2][::1-2*inv]
        prefix,waves=build(examples,names,order,targets[t],"text",query,
                           padding=setting if setting in ("before","between","after") else "none",
                           paraphrase=setting=="alias")
        jobs.append(make_job(prefix,waves,assignment(NAMES[:2]),NAMES[:2],t^inv,
                             t=t, order=order_bit, inv=inv, query=query, setting=setting,
                             position=order.index(t),kind="assignment"))
    return dict(id=ident,pair=pair,targets=targets,examples=examples,jobs=jobs)


def distance(blocks, examples):
    used={r["source"] for b in blocks for r in b["examples"]+b["targets"]}
    for path in V84.glob("block_*.json"):
        b=json.loads(path.read_text())
        used.update(r["source"] for r in b["examples"]+b["targets"])
    rows=json.loads((V81/"manifest.json").read_text())
    rows.sort(key=lambda r: sha256(f"{SEED}/{r['id']}".encode()).hexdigest())
    selected=defaultdict(list)
    for row in rows:
        k=row["category"]
        if row["fold"]==1 or row["source"] in used or len(selected[k])==2:
            continue
        if match(old_signature(row,"sound"),old_signature(row,"text")):
            selected[k].append(row)
            used.add(row["source"])
    ident=0
    for pair,ex in examples.items():
        aa,bb=[selected[r["category"]] for r in ex]
        for a,b in zip(aa,bb):
            yield paired_jobs(ident,pair,ex,[a,b],("none","before","between","after"))
            ident+=1


def aliases(examples,queries):
    ident=0
    for pair,ex in examples.items():
        for rep,(a,b) in enumerate(zip(*(z[:2] for z in queries[pair]))):
            block=paired_jobs(ident,pair,ex,[a,b],("canonical","alias"))
            ident+=1
            if rep==0:
                categories=[r["category"] for r in ex]
                for idx,setting,reverse in product(range(2),("canonical","alias"),range(2)):
                    desc=(ALIASES if setting=="alias" else DESCRIPTIONS)[categories[idx]]
                    ca,cb=[DESCRIPTIONS[k] for k in categories][::1-2*reverse]
                    block["jobs"].append(make_job(START+f"Description: {desc}\n",[],
                        f"Which event does the description mean? A: {ca}. B: {cb}. Reply with just A or B.",
                        "AB",idx^reverse,kind="alias_control",setting=setting))
            yield block


def main():
    blocks=json.loads((V85/"manifest.json").read_text())["blocks"]
    ex={b["pair"]:b["examples"] for b in blocks}
    queries=targets_by_pair(blocks)
    variants={86:diagnostic(blocks),87:neutral(ex,queries),88:four_rows(ex,queries),
              89:distance(blocks,ex),90:aliases(ex,queries)}
    for version, variant in variants.items():
        d=next(ROOT.glob(f"v{version:03}_*"))
        frozen=list(variant)
        assert frozen
        with (d/"jobs.json").open("x") as f:
            json.dump(dict(version=version,seed=SEED,blocks=frozen),f,ensure_ascii=False)
            f.write("\n")
        print(version,len(frozen),sum(len(b["jobs"]) for b in frozen),flush=True)

if __name__=="__main__":
    main()
