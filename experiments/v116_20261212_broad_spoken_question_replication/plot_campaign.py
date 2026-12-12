"""Show route gaps and rule position by question format."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
V118=next(HERE.parent.glob("v118_*"))


def main():
    broad=json.loads((HERE/"summary.json").read_text())["strata"]
    options=json.loads((V118/"summary.json").read_text())["effects"]
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.2),layout="constrained")
    ax=axes[0]
    for color,offset,(split,label) in zip(("#26529D","#BC5334","#548165"),(-.18,0,.18),
                                            (("all","All sources"),("recognized","Recognized"),("matched","Strict match"))):
        data=broad[split]["effects"]
        vs=[data["slt"]["acc"]["text_question_gap"]]+[data[q]["acc"]["spoken_question_gap"] for q in ("slt","awb")]
        a=np.array([[x["mean"],*x["ci95"]] for x in vs])*100
        err=np.maximum(0.,np.vstack([a[:,0]-a[:,1],a[:,2]-a[:,0]]))
        ax.errorbar(np.arange(3)+offset,a[:,0],yerr=err,color=color,label=label,capsize=3,fmt="o")
    ax.axhline(0,color=".6",lw=1)
    ax.set_xticks(range(3),["Written","TTS · slt","TTS · awb"])
    ax.set_ylabel("Written target advantage (percentage points)")
    ax.set_title("220 new recordings")
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1]
    modes=["original","text","slt","awb"]
    pos=np.arange(len(modes))
    for pos_key,label,off,color in (("first","Correct rule first",-.16,"#26529D"),
                                      ("second","Correct rule last",.16,"#BC5334")):
        a=np.array([[options[m]["acc"][pos_key]["mean"],*options[m]["acc"][pos_key]["ci95"]] for m in modes])*100
        err=np.maximum(0.,np.vstack([a[:,0]-a[:,1],a[:,2]-a[:,0]]))
        ax.errorbar(pos+off,a[:,0],yerr=err,color=color,label=label,capsize=3,fmt="o")
    ax.set_ylabel("Assignment accuracy (%)")
    ax.set_xticks(pos,["Original","Written","TTS · slt","TTS · awb"])
    ax.set_title("Answer choices kept in the question")
    ax.legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.savefig(HERE/"spoken_question_effects.png",dpi=200)

if __name__=="__main__":
    main()
