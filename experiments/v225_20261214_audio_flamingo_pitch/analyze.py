"""Summarize matched-transcript controls and native AF3 pitch comparisons."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def scores(rows, direction):
    source=defaultdict(list)
    pooled=defaultdict(list)
    hits=ab=0
    for r in rows:
        s=(-1)**(r["order"]+r["mapping"])*direction
        source[r["source"]].append((r["logits"][0]-r["logits"][1])*s)
        pooled[r["source"]].append((r["pooled"][0]-r["pooled"][1])*s)
        hits+=r["top"]==("A" if s>0 else "B")
        ab+=r["top"] in ("A","B")
    assert all(len(v)==4 for v in source.values())
    return dict(pair_directions_correct=sum(int(np.mean(x)>0) for x in source.values()),pairs=len(source),
                pooled_pair_directions_correct=sum(int(np.mean(x)>0) for x in pooled.values()),
                top_correct=int(hits),top_ab=int(ab),runs=len(rows),
                mean_signed=float(np.mean(list(source.values()))))


def main():
    output={}
    for model in ("qwen2_audio","voxtral","audio_flamingo3"):
        rows=list(map(json.loads,(ROOT/model/"predictions.jsonl").read_text().splitlines()))
        words=[r for r in rows if r["level"]==0]
        assert len(words)==64
        output[model]=dict(phrase_control=scores(words,1))
        if model=="audio_flamingo3":
            assert len(rows)==320
            for level in (-500,500):
                output[model][level]=scores([r for r in rows if r["level"]==level],-1 if level<0 else 1)
        else:
            assert len(rows)==64
    with (ROOT/"summary.json").open("x") as f:
        json.dump(output,f,indent=2)
        f.write("\n")
    print(output)


if __name__=="__main__":
    main()
