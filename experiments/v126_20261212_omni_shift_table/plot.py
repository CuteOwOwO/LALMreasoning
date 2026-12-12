"""Compare where first-token answers land on a shared recognition cohort."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'summary.json').read_text())
common=data['audio']['cohorts']['common']
modes=['text','tts','sound']
mode_labels=['Written caption','Spoken caption','Environmental sound']
outcomes=['correct','event_only','shift_only','both_wrong','outside']
legend=['Correct','Right event, wrong shift','Wrong event, right shift','Both wrong','Other']
colors=['#00748A','#E69F00','#94538D','#545F70','#CFD5DB']

fig, axes=plt.subplots(1,2,figsize=(10,4.3),sharex=True,sharey=True)
for ax, model, title in zip(axes,('audio','omni'),('Qwen2-Audio-7B','Qwen2.5-Omni-3B'),strict=True):
    cells=data[model]['summaries']['top1/common']['cells']
    for i,(mode, label) in enumerate(zip(modes,mode_labels,strict=True)):
        counts=cells[mode]
        total=sum(counts.values())
        left=0
        for key, color, description in zip(outcomes,colors,legend,strict=True):
            value=100*counts.get(key,0)/total
            ax.barh(i,value,left=left,height=.55,color=color,label=description if i==0 else None)
            if value>=9:
                ax.text(left+value/2,i,f'{value:.0f}%',ha='center',va='center',
                        color='#20252A' if key=='event_only' else 'white',fontsize=9)
            left+=value
    ax.set(xlim=(0,100),yticks=range(3),yticklabels=mode_labels,xlabel='All responses (%)',title=title)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=0)
axes[0].invert_yaxis()
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncols=3,frameon=False,fontsize=9)
fig.suptitle(f'Which cell did each model answer?\n{common} recordings recognized by both models')
fig.subplots_adjust(left=.19,right=.98,top=.78,bottom=.25,wspace=.14)
for suffix in ('png','pdf'):
    fig.savefig(HERE/f'cross_model_error_cells.{suffix}',dpi=180)
