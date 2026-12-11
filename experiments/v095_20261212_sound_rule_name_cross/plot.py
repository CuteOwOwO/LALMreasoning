"""Plot paired position effects across the same six response wordings."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    data=json.loads((HERE/"summary.json").read_text())["effects"]["acc"]["conditions"]
    labels=[]
    for key in data:
        pair,rev=key.rsplit("/",1)
        names=pair.split("/")
        if rev=="1":
            names.reverse()
        labels.append(" or ".join(names))
    y=np.arange(len(labels))
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    for mode,offset,color,label in (("text",-.13,"#2C58A6","Written rules"),
                                    ("sound",.13,"#BB5427","Sound examples")):
        values=np.array([[entry[mode]["mean"],*entry[mode]["ci95"]] for entry in data.values()])*100
        ax.errorbar(values[:,0],y+offset,xerr=np.maximum(0.,np.stack((values[:,0]-values[:,1],values[:,2]-values[:,0]))),
                    fmt="o",color=color,label=label,markersize=5,capsize=3)
    ax.axvline(0,color="#78848E",lw=1)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy advantage of the second rule row (percentage points)")
    ax.legend(frameon=False,loc="lower right")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.18)
    fig.savefig(HERE/"rule_position_effects.png",dpi=180)

if __name__=="__main__":
    main()
