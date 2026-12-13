"""Two views of the same 154 clips, each point is one recording."""
from build import ROOT,json
from stats import partial,grouping,vec,BASE
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows=[r for r in json.loads((ROOT/'recordings.json').read_bytes())['fp'] if r['mode']=='sound']
s=json.loads((ROOT/'summary.json').read_bytes())['fp']
g=grouping(rows)
z=np.stack([vec(rows,k) for k in ['AS','BS',*BASE]])
fig,axes=plt.subplots(1,2,figsize=(10,5.4))
fig.subplots_adjust(top=.77,bottom=.23,wspace=.23,left=.09,right=.97)
fig.text(.06,.915,'Does the ranking of recordings carry over?',fontsize=17,weight='bold',color='#1a3348')
fig.text(.06,.855,'154 recordings  /  Each dot compares two rule changes on the same audio clip',fontsize=11,color='#36576b')
limit=np.ceil(max(np.max(abs(partial(a,g))) for a in [z[:2],z])*2+.1)/2
for ax,title,group,key in zip(axes,['Within species','After recognition and signal controls'],[z[:2],z],['primary','residual']):
    x,y=partial(group,g)
    ax.axvline(0,color='#bdc6d1',lw=.8)
    ax.axhline(0,color='#bdc6d1',lw=.8)
    for (name,ix),color in zip(g.items(),['#127790','#ec9734','#af4772','#459d82','#6c66ba','#676767']):
        ax.scatter(x[ix],y[ix],label=name.title(),color=color,s=31,alpha=.83,edgecolors='white',linewidths=.4)
    fit=(x@y)/(x@x)
    span=np.array([min(x),max(x)])
    ax.plot(span,fit*span,c='#152d45',lw=1.35)
    lo,hi=s[key]['ci']
    ax.set_title(title+'\n'+f"r = {s[key]['r']:.2f}    (95% CI {lo:.2f} to {hi:.2f})",loc='left',color='#1a3348',fontsize=11)
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),xlabel='Baby names  /  response in logits')
    ax.spines[['right','top']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#b1bfca')
    ax.tick_params(colors='#486372',labelsize=9)
axes[0].set_ylabel('Call words  /  response in logits')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.04))
fig.text(.055,.015,'Response measures movement in scores when assignments swap. It does not require the chosen answer to change.',fontsize=9,color='#36576b')
fig.savefig(ROOT/'retest.png',dpi=145)
