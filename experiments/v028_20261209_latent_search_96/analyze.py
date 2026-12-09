"""Apply the frozen v026 lexical gates to all 12 batches and count attrition."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v026_*"))
spec = importlib.util.spec_from_file_location("v026_scoring", PARENT / "analyze.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def report(b):
    counts = {}
    for arm in ("initial", "walk", "optimized"):
        entries = b["entries"][arm]
        counts[arm] = dict(points=len(entries), same_word=sum(r["valid_candidate"] for r in entries),
                           heldout=sum(r["heldout_naming"] for r in entries), final=sum(r["passes"] for r in entries))
    return counts


def main():
    assert load(ROOT/"completed.json")["batches"] == list(range(1,12))
    seed = load(PARENT/"runtime.json")["seed"]
    batches = []
    starts = set()
    records = []
    for number in range(12):
        path = ROOT/f"batch_{number:02d}" if number else PARENT
        meta = load(path/"runtime.json")
        assert meta["seed"] == seed + number and meta["status"] == "complete"
        assert all(digest(path/f) == h for f,h in meta["artifact_hashes"].items())
        assert all(digest(Path(f)) == h for f,h in meta["hashes"].items())
        with np.load(path/"points.npz") as points:
            for z in points["initial"]:
                starts.add(hashlib.sha256(z.tobytes()).digest())
        if number:
            original.HERE = path
            original.main()
        b = load(path/"summary.json")
        assert b["records"] == 210 and b["distinct_names_required"] == 2
        counts = report(b)
        batch = dict(number=number, seed=meta["seed"], secs=meta["elapsed_seconds"],
                     start=b["start"]["objective"], end=b["end"]["objective"], counts=counts,
                     bell=b["entries"]["bell"][0]["normalized"], dog=b["entries"]["dog"][0]["normalized"],
                     candidates=b["candidates"])
        batches.append(batch)
        for arm in ("optimized","initial","walk"):
            for e in b["entries"][arm]:
                records.append(dict(batch=number,arm=arm,**e))
        if number:
            (path/"README.md").write_text(f"# 第 {number} 批\n\n父方案見 [v028](../README.md)。Seed {meta['seed']}，8 個起點，32 步。210 份回答已驗 hash。梯度點兩搜尋提示同名 {counts['optimized']['same_word']}/8，完整通過 {counts['optimized']['final']}/8。詳見本批 summary.json 與 responses.jsonl。\n")
    assert len(starts)==96
    scopes={}
    for scope,data in [("fresh",batches[1:]),("all",batches)]:
        by_arm={}
        for arm in ("optimized","initial","walk"):
            by_arm[arm]={k:sum(b["counts"][arm][k] for b in data) for k in
                         ("points","same_word","heldout","final")}
        passing_batches=sum(bool(b["candidates"]) for b in data)
        first=Counter(r["normalized"][0] for r in records if r["arm"]=="optimized" and
                      r["batch"] in {b["number"] for b in data})
        scopes[scope]=dict(by_arm=by_arm,passing_batches=passing_batches,batches=len(data),
               end_objective_median=statistics.median(b["end"] for b in data),
               distinct_passed=sorted({c for b in data for c in b["candidates"]}),
               first_question_counts={k or "(unparsed)":v for k,v in first.most_common()},
               zero_event_upper95_batch=1-.05**(1/len(data)) if passing_batches==0 else None)
    out=dict(scopes=scopes,batches=batches,starts_unique=len(starts),output_records=210*len(batches),
             new_seconds=load(ROOT/"completed.json")["elapsed_seconds"],
             sources={str(p):digest(p) for p in (ROOT/"protocol.md",ROOT/"run.py",ROOT/"analyze.py",
                    PARENT/"analyze.py",PARENT/"run.py",PARENT/"runtime.json",PARENT/"summary.json")})
    (ROOT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    (ROOT/"point_scores.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records))
    print(json.dumps(scopes,indent=2))


if __name__ == "__main__":
    main()
