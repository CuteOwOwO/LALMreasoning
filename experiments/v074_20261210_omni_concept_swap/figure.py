"""Plot empirical counts from the two complete, unfiltered evaluations."""
import json
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
HERE=Path(__file__).resolve().parent
d71=next(HERE.parent.glob('v071_*'));base=json.loads((d71/'summary.json').read_text());new=json.loads((HERE/'summary.json').read_text())
font=font_manager.FontProperties(fname=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK TC'],text=True))
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.9),gridspec_kw={'width_ratios':[1,1.34]})
fig.subplots_adjust(left=.09,right=.97,bottom=.20,top=.76,wspace=.42)
modes=['sound','photo','text','tts','print'];l=['真聲','照片','文字','朗讀','印字圖']
nums=[base[m]['test']['dog_ok'] for m in modes];y=np.arange(len(nums))
a.barh(y,nums,color='#247c77');a.set_yticks(y,l,fontproperties=font);a.invert_yaxis()
a.set_xlim(0,18);a.set_xticks([0,4,8,12,16])
for yy,n in zip(y,nums):a.text(n+.2,yy,str(n),va='center',fontsize=9)
a.set_title('天然五入口：模型兩問都說狗',fontproperties=font)
a.set_xlabel('留出的 16 組狗，各來源命中數',fontproperties=font)
families=['five_off','natural_off','permuted'];animals=['dog','cat','frog','bird']
mat=np.array([[new[m]['table'][x].get(x,0) for x in animals] for m in families])
b.imshow(mat,vmin=0,vmax=64,cmap='Blues',aspect='auto')
for (i,j),v in np.ndenumerate(mat):b.text(j,i,str(v),ha='center',va='center',color='white' if v>33 else '#202737')
b.set_xticks(range(4),['狗','貓','蛙','鳥'],fontproperties=font);b.set_yticks(range(3),['五路＋擾動','真聲照片＋擾動','打亂通道'],fontproperties=font)
b.set_xlabel('種子物種（每格 64 個新配方）',fontproperties=font);b.set_title('新種子：自由描述和物種題都命中',fontproperties=font)
fig.text(.08,.89,'從自然輸入找到種子，再測新的人工位置',fontproperties=font,fontsize=16)
fig.savefig(HERE/'open_names_and_swaps.png',dpi=160)
