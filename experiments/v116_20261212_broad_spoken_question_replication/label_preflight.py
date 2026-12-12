"""Check exact response-prefix token boundaries for all frozen answer choices."""
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent.parent
MODEL=Path("/mnt/local/i_Angus/lalm_reasoning/omni64/model")
PREFIX="<|im_end|>\n<|im_start|>assistant\n"

def main():
    tokenizer=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    prefix=tokenizer.encode(PREFIX,add_special_tokens=False).ids
    failed={}
    vocabulary={}
    for v in range(96,119):
        d=next(ROOT.glob(f"v{v:03d}_*"))
        data=json.loads((d/"jobs.json").read_text())
        labels=sorted({name for b in data["blocks"] for j in b["jobs"] for name in j["labels"]})
        for name in labels:
            encoded=tokenizer.encode(PREFIX+name,add_special_tokens=False)
            vocabulary[name]=encoded.tokens[len(prefix):]
            if encoded.ids[:-1]!=prefix:
                failed.setdefault(v,[]).append(name)
    print(json.dumps(dict(labels=vocabulary,failed=failed),indent=2))
    assert failed=={115:["Helen","Iris"]}

if __name__=="__main__":
    main()
