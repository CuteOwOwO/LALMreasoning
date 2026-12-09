"""An external behavioral embedding compared to previously fixed Qwen distances."""
import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import scipy
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
REV="5f80103ef4c9eb29477c4cadb1c9c54476d59e97"
BASE="https://raw.githubusercontent.com/ViCCo-Group/VICE/"+REV+"/"
BROAD={"cat":"mammal","cow":"mammal","crow":"bird","dog":"mammal","frog":"amphibian",
       "hen":"bird","pig":"mammal","rooster":"bird","sheep":"mammal"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def std_rank(vals):
    r=rankdata(vals)
    return (r-r.mean())/np.linalg.norm(r-r.mean())


def main():
    assert not (HERE/"summary.json").exists()
    sources={}
    for remote in ["data/files/things_concepts.tsv","data/files/item_names.tsv","embeddings/things/final_embedding.npy"]:
        dest=HERE/Path(remote).name
        if not dest.exists():
            with urlopen(BASE+remote,timeout=30) as response:
                dest.write_bytes(response.read())
        sources[remote]=sha(dest)
    table=list(csv.DictReader((HERE/"things_concepts.tsv").read_text().splitlines(),delimiter="\t"))
    names=[r["uniqueID"] for r in table]
    features=np.load(HERE/"final_embedding.npy",allow_pickle=False)
    assert features.shape[0]==len(names)==len(set(names))==1854
    datafile=next(HERE.parent.glob("v022_*/shape.json"))
    qwen=json.loads(datafile.read_text())
    labels=[c for c in qwen["labels"] if c in names]
    chosen=[qwen["labels"].index(c) for c in labels]
    indices=[names.index(c) for c in labels]
    itemrows=csv.DictReader((HERE/"item_names.tsv").read_text().splitlines(),delimiter="\t")
    assert [row["uniqueID"] for row in itemrows]==names
    v=features[indices].astype("float64")
    assert np.all(np.isfinite(v))
    left,right=np.triu_indices(len(labels),1)
    adj={"negative_dot":-(v@v.T)[left,right],"euclidean":pdist(v)}
    perms=np.array(list(itertools.permutations(range(len(labels)))),dtype=np.int8)
    classes=np.array([BROAD[c] for c in labels])
    conditional=(classes[perms]==classes).all(axis=1)
    output={}
    for metric,d in adj.items():
        h=squareform(std_rank(d))
        results={}
        for mode in ("sound","text","tts"):
            ranks=[]
            for split in ("train","test"):
                full=squareform(qwen["distances"][mode+"_"+split])
                ranks.append(std_rank(full[np.ix_(chosen,chosen)][left,right]))
            avg=np.mean(ranks,axis=0)
            obs=avg@h[left,right]
            ge=gc=0
            for start in range(0,len(perms),8192):
                p=perms[start:start+8192]
                mask=h[p[:,left],p[:,right]]@avg>=obs-1e-12
                ge+=int(mask.sum())
                gc+=int((mask & conditional[start:start+len(p)]).sum())
            results[mode]=dict(rho=obs,p=ge/len(perms),p_within_taxon=gc/int(conditional.sum()))
        output[metric]=results
    report=dict(overlap=labels,excluded=sorted(set(qwen["labels"])-set(labels)),official_row_ids=indices,
                shape=features.shape,reference_urls=BASE,hashes=sources,permutations=len(perms),
                conditional_permutations=int(conditional.sum()),python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,input_sha=sha(datafile),run_sha=sha(Path(__file__)),
                protocol_sha=sha(HERE/"protocol.md"),summary=output)
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
