#!/usr/bin/env python3
"""Build the descriptive report using validation-selected content layers."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
NAMES=['Natural sound','Text','TTS']

def main():
    metrics=json.loads((OUT/'metrics.json').read_text())
    centered=json.loads((OUT/'centered_transfer.json').read_text())
    selected={}
    for view in ['anchor','content_mean']:
        eligible=[r for r in metrics if r['task']=='concept_all' and r['view']==view and r['normalization']=='raw']
        selected[view]=sorted(eligible,key=lambda r:(-r['validation_balanced_accuracy'],r['layer']))[0]['layer']
    (OUT/'validation_selected_layers.json').write_text(json.dumps(selected,indent=2)+'\n')
    sections=[]
    fig,axs=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for i,(view,layer) in enumerate(selected.items()):
        chosen=[r for r in metrics if r['view']==view and r['layer']==layer]
        modality=next(r for r in chosen if r['task']=='modality' and r['normalization']=='raw')
        concept=next(r for r in chosen if r['task']=='concept_all' and r['normalization']=='raw')
        nuisance=next(r for r in chosen if r['task']=='modality_nuisance')
        unit=next(r for r in chosen if r['task']=='modality' and r['normalization']=='unit')
        mats=[]
        for data,condition in [(chosen,'Raw'),(centered,'Training-mean centered')]:
            matrix=np.full((3,3),np.nan)
            for r in data:
                if r['layer']==layer and r['view']==view and (condition!='Raw' or (r['task']=='concept_transfer' and r['normalization']=='raw')):
                    if 'source_modality' in r:matrix[r['source_modality'],r['target_modality']]=r['test_balanced_accuracy']
            mats.append(matrix)
        for j,matrix in enumerate(mats):
            ax=axs[i,j];im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis')
            for a in range(3):
                for b in range(3):ax.text(b,a,f'{100*matrix[a,b]:.1f}',ha='center',va='center',color='white' if matrix[a,b]<.6 else 'black')
            ax.set(xticks=range(3),xticklabels=NAMES,yticks=range(3),yticklabels=NAMES,
                   xlabel='Test modality',ylabel='Training modality',title=f'{view}, layer {layer}: '+['Raw','Training mean removed'][j])
        table='\n'.join('| '+NAMES[a]+' | '+' | '.join(f'{100*mats[0][a,b]:.1f} → {100*mats[1][a,b]:.1f}' for b in range(3))+' |' for a in range(3))
        sections.append(f'''## {view}：validation 選第 {layer} 層

按概念分類validation balanced accuracy選層，同分取較早層，沒有按test挑最好結果。

- 三模態分類test：{100*modality['test_balanced_accuracy']:.2f}%；單位向量控制：{100*unit['test_balanced_accuracy']:.2f}%。
- 只用token長度、內容長度、聲音長度、norm：{100*nuisance['test_balanced_accuracy']:.2f}%。
- 三模態合併訓練的九概念分類test：{100*concept['test_balanced_accuracy']:.2f}%。

下表是概念分類器的train→test transfer；每格為原始表示 → 移除各模態training均值後，百分比。各列alpha只用來源模態validation選，target test未校準。每格54筆，chance=11.1%。

| 訓練來源 | 真實聲音 | 文字 | TTS |
|---|---:|---:|---:|
{table}
''')
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.6,label='Concept balanced accuracy')
    fig.savefig(OUT/'transfer_heatmaps.png',dpi=180);plt.close(fig)
    text='''# v006 結果：模態資訊與概念資訊可以同時可讀

日期2026-12-09。模型Qwen2-Audio-7B-Instruct，固定revision見README。972輸入、324配對，9動物概念。這版沒有訓練主模型或adapter。

**主要觀察：在本資料與線性probe設計下，三種來源可被分開，同時概念也能被讀出。來源可分不等於沒有共同概念。**

原始train/validation/test=648/162/162輸入，每個split各模態／概念平衡；test是每概念6配對，並保留新完整文字模板與未訓練TTS voice。音訊按hash去重，但沒有來源錄音ID，不能保證原始來源獨立。alpha以validation選，不把probe訓練當成主模型改善。

上述所有分類與transfer用問題之前的狀態，沒有讀推理題或答案。merged-input layer0的共同anchor在模態與概念分類分別為33.3%、11.1%，是常數token預期的機率基線，沒有從檔名或標籤偷偷讀內容。

'''+ '\n'.join(sections)+'''
## 怎麼解讀

內容平均在較早層已可用合併模態probe讀概念，但跨模態分類器不一定可直接沿用；晚層共同anchor的跨模態讀取較相容。這是兩種讀取位置／表示的觀察，不能稱某層是唯一「語意層」或「推理層」。

移除training模態均值可以改善部分transfer，但未消除所有差距；這沒有更新主模型，也沒有使用test均值。只能說部分讀取障礙與全域偏移相容，不能推論偏移造成下游推理錯誤。需要v007行為評估及後續受控介入。

長度與norm baseline本身已能辨識不少來源，所以三模態100%分類不能全解釋成深層語意分離。單位向量控制仍不能排除其他格式線索。每層兩種view、三模態pairwise、未見概念的modality判別與label permutation結果均保存在metrics.json，不挑圖替代完整曲線。

## 圖與原始資料

![逐層分類](analysis/probe_curves.png)

![跨模態概念分類](analysis/transfer_heatmaps.png)

`analysis/metrics.json`保存2104組探針指標；`analysis/predictions.jsonl`保存逐例預測。`analysis/centered_transfer.json`保存612組均值控制結果，`analysis/training_modality_means.npy`是training-only均值。`analysis/class_geometry.json`是九概念centroid CKA與置換null；九個點是很小的概念幾何，不能當整個表示空間等價性證明。

大型逐例activation存本機/mnt/local/i_Angus/lalm_reasoning/v006/features，路徑與SHA在features_index.jsonl；是本機資產，尚未複製到可攜封包。精確命令與初始啟動失敗見README，pipeline已完成、GPU由後續v007使用。主分析CPU四threads，未改動其他使用者工作。
'''
    (ROOT/'REPORT.md').write_text(text)
    print('Report written; selected layers',selected)

if __name__=='__main__':main()
