"""Evaluate eight equivalent one-step rule forms on paired source inputs."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(next(HERE.parent.glob("v038_*"))))
from engine import Runner, V6, save, sha

PAIRS = (("dog", "cow"), ("cat", "sheep"), ("crow", "hen"), ("frog", "pig"))
WORDS = (("red", "blue", "north", "south"), ("gold", "silver", "day", "night"),
         ("tree", "rock", "left", "right"), ("book", "pen", "hot", "cold"))


def queries(pair):
    for lex, style, swap, inv in product(range(4), range(2), range(2), range(2)):
        u, v, a, b = WORDS[lex]
        x, y = (v, u) if swap else (u, v)
        p, q = reversed(pair)
        x, y = y, x
        if style == 0:
            prompt = (f" Use the animal in the input. Example: if a horse maps to circle and circle maps to river, a horse ends at river."
                      f"\nAnimal to label: {p} -> {x}; {q} -> {y}.\nTable: {u} -> {a}; {v} -> {b}.\nFind the final label for the input animal.")
        else:
            prompt = (f" Follow two instructions for the animal in the input. For example, a horse assigned circle would finish at river if circle leads to river."
                      f"\nAssign {x} to {p} and {y} to {q}.\nThen {u} leads to {a} and {v} leads to {b}.\nWhere does the animal finish?")
        first, second = (b, a) if inv else (a, b)
        yield dict(id=f"{lex}_{style}_{swap}_{inv}", prompt=prompt+f" Options: (A) {first}; (B) {second}. Answer A or B.",
                   stem="The correct option is", labels=["A", "B"], gold_A_for=pair[swap ^ inv])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=int, choices=(0, 1))
    shard = parser.parse_args().shard
    runner = Runner([Path(__file__), HERE/"protocol.md"])
    folder = HERE/f"shard{shard}"
    folder.mkdir(exist_ok=True)
    qs = {j: list(queries(p)) for j, p in enumerate(PAIRS) if j % 2 == shard}
    prep = {j: runner.prepare(q) for j, q in qs.items()}
    save(folder/"queries.json", qs)
    meta = folder/"runtime.json"
    if meta.exists():
        assert json.loads(meta.read_text())["hashes"] == runner.meta["hashes"]
    else:
        save(meta, runner.meta)
    source = list(map(json.loads, (V6/"manifest.jsonl").read_text().splitlines()))
    start = time.monotonic()
    counts = {}
    for j in qs:
        controls = [dict(sample_id=f"blank_{j}_{i}", concept="blank", text=t, modality="text")
                    for i, t in enumerate(("", "There is an animal."))]
        controls += [dict(sample_id=f"control_{a}_{i}", concept=a, text=t, modality="text")
                     for a in PAIRS[j] for i, t in enumerate((f"This is a {a}.", f"The animal represented here is a {a}."))]
        natural = [r for r in source if r["concept"] in PAIRS[j] and r["item"] >= 24 and r["modality"] in ("sound", "text")]
        assert len(natural) == 48
        for i, r in enumerate(controls + natural):
            dest = folder/(r["sample_id"]+".json")
            if not dest.exists():
                save(dest, runner.score(r, prep[j], batch=8))
            counts[dest.name] = sha(dest)
            if i % 12 == 0:
                print(j, i, r["sample_id"], round(time.monotonic()-start), flush=True)
    save(folder/"complete.json", dict(hashes=counts, seconds=time.monotonic()-start,
                                     peak_bytes=torch.cuda.max_memory_allocated()))
if __name__ == "__main__":
    main()
