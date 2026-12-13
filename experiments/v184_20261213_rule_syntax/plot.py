"""Display the frozen comparisons. Text counts are descriptive, audio shows cluster intervals."""
from analyze import ROOT, read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

data=read(ROOT/'summary.json')['fp']
fig,axes=plt.subplots(1,2,figsize=(12.7,5),gridspec_kw={'width_ratios':[1.65,1]})
fig.subplots_adjust(left=.18,right=.94,bottom=.21,top=.74,wspace=.4)
fig.text(.028,.92,'Can a different sentence change the answer?',fontsize=18,weight='bold',color='#1c324a')
fig.text(.028,.85,'Same game, question and choices. Only the two assignment lines change.',fontsize=12,color='#354f63')
colors=['#10679a','#bb541c']
ax=axes[0]
for i,g in enumerate(['old','new']):
    for k in range(6):
        row=data[g]['table'][str(k)]
        y=5-k+(.14 if i==0 else -.14)
        ax.plot([0,row['both']],[y,y],lw=1.5,c=colors[i],alpha=.5)
        ax.scatter(row['both'],y,color=colors[i],s=42,label=['Original six species','Six added species'][i] if k==0 else None)
        ax.text(row['both']+.75,y,str(row['both']),color=colors[i],va='center',fontsize=9)
ax.set_yticks(range(5,-1,-1),['0   Original','1   Add “The”','2   Replace colon with “is”','3   Both changes','4   A baby dog is called…','5   …is the word for a baby dog'])
ax.set_xticks(range(0,25,4))
ax.set_xlim(0,24)
ax.set_title('Text  /  Correct under both assignments (out of 24)',loc='left',fontsize=11,weight='bold')
ax.legend(loc='upper center',bbox_to_anchor=(.45,-.135),frameon=False,ncol=2,fontsize=9)
ax=axes[1]
ax.set_title('Sound  /  Change from original',loc='left',fontsize=11,weight='bold')
ax.axvline(0,lw=1,color='#7e8996',ls='--')
for k,y in [(3,1),(4,0)]:
    row=data['sound']['table'][str(k)]
    a,b=[v*100 for v in row['ci']]
    d=100*row['delta']
    ax.plot([a,b],[y,y],color='#097364',lw=2.6)
    ax.scatter(d,y,c='#097364',s=56)
    ax.text(d,y+.14,f'{d:+.1f} pp',ha='center',color='#097364',weight='bold')
ax.set_yticks([1,0],['3','4'])
ax.set_ylim(-.5,1.6)
lim=max(abs(c*100) for k in ('3','4') for c in data['sound']['table'][k]['ci'])
ax.set_xlim(-lim*.45 if min(data['sound']['table'][k]['ci'][0] for k in ('3','4'))>=0 else -lim*1.2,lim*1.2)
ax.set_xlabel('Percentage points',fontsize=10)
for ax in axes:
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,labelsize=9)
    ax.grid(axis='x',color='#dfe8eb',lw=.7)
    ax.set_axisbelow(True)
fig.text(.028,.033,'Text: four orderings per species. Sound: 48 clips from the original six species. Bars show 95% bootstrap intervals by source within species.',fontsize=9,color='#354f63')
fig.savefig(ROOT/'syntax.png',dpi=140)
