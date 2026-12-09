"""Reproduce the aggregate finite-horizon campaign figure from summary JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent/"experiments"


def load(version, name="summary.json"):
    return json.loads((next(EXP.glob(version+"_*"))/name).read_text())


def main():
    a,b,c,d=[load(v) for v in ("v046","v051","v050","v053")]
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.6),constrained_layout=True)
    modes=("sound","text","tts")
    names=("Real sound","Text","Spoken text")
    colors=("#196a87","#a24a24","#647123")
    for m,label,color in zip(modes,names,colors):
        vals=a["modes"][m]["values"]
        axes[0,0].plot(a["depths"],vals["mass"],"o-",label=label,color=color)
        axes[0,0].plot(a["depths"],vals["transport_mass"],"--",color=color,alpha=.65)
        res=np.array(b["results"][m])
        axes[0,1].plot(b["depths"],res[:,2],"o-",label=label,color=color)
        axes[0,1].plot(b["depths"],res[:,0],":",color=color)
        traj=np.array(d["modes"][m])
        axes[1,0].plot(d["depths"],traj[:,0],"o-",color=color,label=label)
        axes[1,0].plot(d["depths"],traj[:,1],"--",color=color,alpha=.48)
    for ax in [axes[0,0],axes[0,1],axes[1,0]]:
        ax.axhline(.5,color=".7",lw=.8)
        ax.set_xticks([0,1,2,4])
        ax.set_ylim(.4,1.02)
        ax.set_xlabel("Number of transitions")
        ax.grid(axis="y",alpha=.2)
    axes[0,0].axvspan(.6,4.1,color=".82",alpha=.22,zorder=0)
    axes[0,1].axvspan(1.55,4.1,color=".82",alpha=.22,zorder=0)
    axes[0,0].text(.03,.06,"Shaded: direct text gate failed",transform=axes[0,0].transAxes,fontsize=8)
    axes[0,1].text(.36,.94,"Shaded: corrected text gate failed",transform=axes[0,1].transAxes,fontsize=8)
    axes[0,0].set_title("A. Direct score vs exact transport")
    axes[0,0].set_ylabel("Probability of the correct answer")
    axes[0,0].legend(title="Solid: direct  ·  Dashed: exact",frameon=False,fontsize=8,title_fontsize=8)
    axes[0,1].set_title("B. Held-out counterfactual rules")
    axes[0,1].set_ylabel("Accuracy")
    axes[0,1].text(.03,.06,"Solid: paired correction   Dotted: raw",transform=axes[0,1].transAxes,fontsize=8)
    axes[1,0].set_title("C. Explicit transition kernels composed")
    axes[1,0].set_ylabel("Probability of the correct answer")
    axes[1,0].text(.03,.06,"Solid: inferred start   Dashed: given start",transform=axes[1,0].transAxes,fontsize=8)
    ax=axes[1,1]
    ax.set_title("D. Block 31 crossing: paired intervention")
    x=np.arange(3)
    for offset,m,color in [(-.18,"sound",colors[0]),(.18,"tts",colors[2])]:
        ax.bar(x+offset,[z[5] for z in c["groups"][m]["means"]],width=.32,color=color,alpha=.85,
               label=names[modes.index(m)])
    ax.set_xticks(x,["Original","Moved inside","Random shift"])
    ax.set_ylim(0,1.04)
    ax.set_ylabel("Initial mapping accuracy")
    ax.legend(frameon=False,fontsize=8,loc="lower right")
    ax.grid(axis="y",alpha=.2)
    fig.savefig(HERE/"finite_horizon_20261210.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":
    main()
