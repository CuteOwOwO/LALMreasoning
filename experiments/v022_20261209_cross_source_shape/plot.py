"""Display all class pairs in fixed alphabetical order from the completed analysis."""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

here = Path(__file__).resolve().parent
data = json.loads((here/"shape.json").read_text())
labels = data["labels"]
modes = ("sound","text","tts")
fig,axes=plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
columns=[]
for ax,m,title in zip(axes,modes,("Animal recordings","Written descriptions","Spoken descriptions")):
    ranks=np.mean([rankdata(data["distances"][m+"_"+s]) for s in ("train","test")],axis=0)
    columns.append(ranks)
    mat=squareform(ranks)
    np.fill_diagonal(mat,np.nan)
    art=ax.imshow(mat,vmin=1,vmax=36,cmap="viridis_r")
    ax.set_xticks(range(len(labels)),labels,rotation=50,ha="right")
    ax.set_yticks(range(len(labels)),labels)
    ax.set_title(title)
fig.colorbar(art,ax=axes,label="Between-animal distance rank (1 = closest)",shrink=.75)
fig.savefig(here/"distance_ranks.png",dpi=160)
plt.close(fig)
pairs=list(combinations(labels,2))
values=np.stack(columns,axis=1)
for i in np.argsort(values.mean(axis=1))[[0,-1]]:
    print(pairs[i],values[i].tolist())
