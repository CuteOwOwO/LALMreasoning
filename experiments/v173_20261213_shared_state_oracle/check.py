"""Enumerate evidence availability and matched counterfactual answers."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
KEYS = ("initial", "scope_device", "witness_b_silent", "episode_origin")


def build():
    worlds = []
    for initial, shared, device, origin in product(range(2), repeat=4):
        record = dict(initial=initial, scope_device=device,
                      witness_b_silent=shared, episode_origin=origin)
        transfer = shared and device
        worlds.append((record, int(initial ^ transfer), int(transfer)))
    return worlds


def evaluate(worlds, access):
    groups = defaultdict(Counter)
    for record, gold, transfer in worlds:
        key = tuple(record[k] for k in access)
        groups[key][gold] += 1
    correct = sum(max(group.values()) for group in groups.values())
    ambiguous = sum(sum(g.values()) for g in groups.values() if len(g)>1)
    return dict(correct=correct,total=len(worlds),ambiguous=ambiguous)


def main():
    worlds = build()
    all_pass = evaluate(worlds, KEYS)
    no_witness = evaluate(worlds, tuple(k for k in KEYS if k!="witness_b_silent"))
    no_scope = evaluate(worlds, tuple(k for k in KEYS if k!="scope_device"))
    no_both = evaluate(worlds, ("initial","episode_origin"))
    hold = sum(record["initial"]==gold for record,gold,transfer in worlds)
    always_transfer = sum((record["initial"]^1)==gold for record,gold,transfer in worlds)
    quad = defaultdict(list)
    for record,gold,transfer in worlds:
        quad[(record["initial"],record["episode_origin"])].append(transfer)
    assert all(sorted(v)==[0,0,0,1] for v in quad.values())
    assert all_pass["correct"]==16 and no_witness["correct"]==no_scope["correct"]==no_both["correct"]==12
    assert hold==12 and always_transfer==4
    full = dict(all=all_pass,no_witness=no_witness,no_scope=no_scope,no_both=no_both,
                always_keep=dict(correct=hold,total=len(worlds),balanced=.5,joint=0.),
                always_transfer=dict(correct=always_transfer,total=len(worlds),balanced=.5,joint=0.))
    (HERE/"results.json").write_text(json.dumps(full,indent=2)+"\n")
    print(full)


if __name__ == "__main__":
    main()
