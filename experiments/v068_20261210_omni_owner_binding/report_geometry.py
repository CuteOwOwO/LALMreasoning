"""Render recognition, cross-source retrieval and native rule accuracy on the held-out split."""
import json
from pathlib import Path
import sys
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
HERE=Path(__file__).resolve().parent
V64=next(HERE.parent.glob('v064_*'));sys.path.insert(0,str(V64))
from design import MODES

def main():
    initial=json.loads((V64/'summary.json').read_text())
    task=json.loads((HERE/'summary.json').read_text())['native']['selector']['five']['owner']
    assert task['eligible']
    labels=['叫聲','照片','文字','朗讀','印字圖']
    font=FontProperties(fname=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK TC'],text=True))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.4,4.4),gridspec_kw={'width_ratios':[1.12,1]})
    fig.subplots_adjust(top=.76,bottom=.19,left=.08,right=.98,wspace=.35)
    mat=100*np.array([[initial['retrieval']['entry'][m][n] for n in MODES] for m in MODES])
    ax.imshow(mat,vmin=0,vmax=100,cmap='Blues')
    ax.set_xticks(range(5),labels,fontproperties=font);ax.set_yticks(range(5),labels,fontproperties=font)
    ax.set_xlabel('用哪一種輸入建立四類參照',fontproperties=font)
    ax.set_ylabel('新輸入的來源',fontproperties=font)
    for (i,j),x in np.ndenumerate(mat):ax.text(j,i,f'{x:.0f}',ha='center',va='center',color='white' if x>=60 else '#223344')
    ax.set_title('入口內容平均向量的物種檢索（%）',fontproperties=font)
    y=np.arange(5)
    bx.barh(y-.17,[100*initial['recognition'][m]/64 for m in MODES],height=.3,color='#8495a4',label='辨識過門檻')
    bx.barh(y+.17,[100*task['per_mode'][m] for m in MODES],height=.3,color='#177e82',label='單次物主題答對')
    bx.invert_yaxis();bx.set_yticks(y,labels,fontproperties=font)
    bx.set_xlim(0,104);bx.set_xlabel('%',fontproperties=font)
    bx.legend(prop=font,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False)
    bx.set_title('同一 Omni 的原生作答',fontproperties=font)
    fig.text(.055,.91,'同一個物種，五種入口',fontproperties=font,fontsize=18)
    fig.text(.055,.825,'四種動物、64 組留出輸入；照片與叫聲按物種配對。左圖機會水準為 25%。',fontproperties=font,fontsize=10)
    fig.savefig(HERE/'omni_routes.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
