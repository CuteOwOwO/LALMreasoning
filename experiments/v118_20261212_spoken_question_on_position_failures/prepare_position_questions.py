"""Give the original choice ordering either as text or as two spoken recordings."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
V96=next(HERE.parent.glob("v096_*"))
sys.path.insert(0,str(V96))
from prepare_campaign import SEED,AUDIO,VOICES,synth,SPEECH
import prepare_campaign as prep

def main():
    prep.ASSETS=HERE/"speech"
    v93=next(HERE.parent.glob("v093_*"))
    original=json.loads((v93/"jobs.json").read_text())
    for b in original["blocks"]:
        jobs=[]
        for j in b["jobs"]:
            base={k:v for k,v in j.items() if k not in ("prefix","waves","question")}
            question=j["question"]
            for mode in ("text",*VOICES):
                if mode=="text":
                    prefix=j["prefix"]+"Question: "+question+"\n"
                    waves=j["waves"]
                else:
                    prefix=j["prefix"]+f"Question: {AUDIO}\n"
                    waves=[*j["waves"],synth(question,mode)]
                jobs.append(dict(base,prefix=prefix,waves=waves,question="",question_route=mode,
                                 target="sound",rule="text"))
        b.update(jobs=jobs,split="reused")
    for name,data in (("jobs.json",dict(original,version=118,seed=SEED)),("speech_manifest.json",SPEECH)):
        with (HERE/name).open("x") as f:
            json.dump(data,f)
            f.write("\n")
    print(sum(len(b["jobs"]) for b in original["blocks"]))

if __name__=="__main__":
    main()
