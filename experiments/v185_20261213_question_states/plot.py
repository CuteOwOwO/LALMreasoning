from extract import read,ROOT,np
import matplotlib.pyplot as plt
s=read(ROOT/'shared.json')['32']['both_no_q']
g=read(ROOT/'followup.json')['by_format_q']
fig,ax=plt.subplots(1,2,figsize=(11,4.9))
fig.subplots_adjust(left=.08,right=.96,bottom=.24,top=.75,wspace=.31)
fig.text(.045,.91,'Rule wording changes how audio targets separate at the end of a question',size=15,weight='bold',color='#16354a')
fig.text(.045,.835,'Exploratory analysis   /   Qwen2.5-Omni-3B   /   Layer 32, before the choices   /   24 recordings',size=11,color='#42566c')
for w,(color,label) in enumerate([('#976025','Short rule'),('#037878','“is called”')]):
    xx=np.arange(4)+.35*w-.175
    for i,(values,n) in enumerate([(s[w]['by_question'],48),([r['correct_sound'] for r in g if r['w']==w],96)]):
        y=np.array(values)*100/n
        ax[i].bar(xx,y,width=.31,color=color,label=label)
        for a,b,z in zip(xx,y,values):
            ax[i].text(a,b+2,str(z),color=color,weight='bold',ha='center',size=10)
for i,t in enumerate(['Target order reversed (out of 48 pairs)','Both assignments correct (out of 96 trials)']):
    ax[i].set_title(t,loc='left',size=12,weight='bold')
    ax[i].set_xticks(np.arange(4),['Q0','Q1','Q2','Q3'])
    ax[i].set_yticks([0,20,40,60,80],[f'{z}%' for z in range(0,81,20)])
    ax[i].set_ylim(0,80)
    ax[i].spines[['top','right','left']].set_visible(False)
    ax[i].grid(axis='y',color='#d2dce2',lw=.6)
    ax[i].set_axisbelow(True)
    ax[i].tick_params(length=0)
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=2,frameon=False)
fig.text(.045,.04,'Numbers above bars are counts. Pairs reuse clips. Each question uses one shared text direction per species pair, fit on the other questions.',size=9,color='#42566c')
fig.savefig(ROOT/'comparison.png',dpi=140)
