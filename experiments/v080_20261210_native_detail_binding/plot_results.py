import json
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

here=Path(__file__).resolve().parent
s=json.loads((here/'summary.json').read_text())
font=FontProperties(fname=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK TC'],text=True))
keys=['1','0.5','0.25','0'];sc=[s['scales'][k] for k in keys]
fig,(a,b)=plt.subplots(1,2,figsize=(9.1,4.1))
fig.subplots_adjust(left=.085,right=.98,bottom=.20,top=.72,wspace=.27)
x=np.arange(4)
for label,vals,marker,col in [('自由命名正確',[z['named']/s['n'] for z in sc],'o','#155f68'),
                           ('物主二選一正確',[z['accuracy'] for z in sc],'s','#bd5b2f')]:
    a.plot(x,100*np.array(vals),marker=marker,color=col,label=label,linewidth=2)
a.set_ylim(0,105);a.set_ylabel('正確率（%）',fontproperties=font);a.legend(prop=font,loc='lower left',frameon=False)
for i,z in enumerate(sc):
    v=z['delta_all'];mean=v['delta'];lo,hi=v['ci95']
    b.vlines(i,lo,hi,color='#155f68');b.plot(i,mean,'o',color='#155f68')
b.axhline(0,color='#999999',linestyle='--',linewidth=1);b.set_ylabel('相對於原生的正解 logit 差變化',fontproperties=font)
for ax in (a,b):
    ax.set_xticks(x,['1','½','¼','0']);ax.set_xlabel('保留的區間內細節比例',fontproperties=font);ax.spines[['top','right']].set_visible(False)
fig.text(.08,.88,'保留音訊長度與位置，只改變區間內細節',fontproperties=font,fontsize=17)
fig.text(.08,.79,'64 段錄音、四類動物、四組臨時主人；右圖為依錄音來源與名字組重抽的 95% 區間。',fontproperties=font)
fig.savefig(here/'detail_binding.png',dpi=170)
