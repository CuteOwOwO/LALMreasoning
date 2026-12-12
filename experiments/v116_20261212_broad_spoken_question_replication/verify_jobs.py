"""Check speech hashes, balanced paired jobs and unique broad sources before inference ends."""
from hashlib import sha256
import json
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V96=next(ROOT.glob("v096_*"))
V118=next(ROOT.glob("v118_*"))


def read(v):
    d=next(ROOT.glob(f"v{v:03d}_*"))
    return json.loads((d/"jobs.json").read_text())["blocks"]


def main():
    counts={}
    for v in range(96,119):
        blocks=read(v)
        for b in blocks:
            assert b["jobs"]
            for j in b["jobs"]:
                assert j["prefix"].count("<|AUDIO|>")==len(j["waves"])
                assert j["gold"] in range(len(j["labels"]))
                assert len(set(j["labels"]))==len(j["labels"])
        assert len({b["id"] for b in blocks})==len(blocks)
        counts[v]=sum(len(b["jobs"]) for b in blocks)
    names=set()
    for p in (V96,V118):
        for item in json.loads((p/"speech_manifest.json").read_text()).values():
            wave=Path(item["path"])
            assert wave.is_file() and sha256(wave.read_bytes()).hexdigest()==item["sha"]
            names.add(item["voice"])
    v116=read(116)
    target_sources=[r["source"] for b in v116 for r in b["targets"]]
    previous={r["source"] for b in read(98) for r in b["targets"]+b["examples"]}
    assert not previous.intersection(target_sources) and len(set(target_sources))==220
    for b in v116:
        coverage=Counter((j["t"],j["target"],j["question_route"]) for j in b["jobs"])
        assert len(coverage)==12 and set(coverage.values())=={4}
    print(json.dumps(dict(counts=counts,planned_to_score=sum(counts.values())-counts[115],
                          voices=sorted(names),broad_sources=len(target_sources)),indent=2))

if __name__=="__main__":
    main()
