#!/usr/bin/env python3
"""Old-trained probes on length-controlled test; use old validation selection."""
import importlib.util,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'v006_20261209_trimodal_geometry'
spec=importlib.util.spec_from_file_location('frozen_probe',PARENT/'analyze.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def load(folder):
    rows=list(map(json.loads,(folder/'manifest.jsonl').read_text().splitlines()))
    index={r['sample_id']:r for r in map(json.loads,(folder/'features_index.jsonl').read_text().splitlines())}
    X=np.stack([np.load(index[r['sample_id']]['feature_path']) for r in rows])
    return rows,index,X

def main():
    rows,oldindex,old=load(PARENT);newrows,newindex,new=load(ROOT)
    assert [r['sample_id'] for r in rows]==[r['sample_id'] for r in newrows]
    mode=np.array([r['modality_id'] for r in rows]);concept=np.array([r['concept_id'] for r in rows]);split=np.array([r['split'] for r in rows]);n=len(rows)
    assert np.array_equal(old[mode==1],new[mode==1]),'Text control should be unchanged'
    a=[(newindex[r['sample_id']]['input_tokens'],newindex[r['sample_id']]['content_tokens'],newindex[r['sample_id']]['audio_seconds']) for r in rows if r['modality']=='sound']
    b=[(newindex[r['sample_id']]['input_tokens'],newindex[r['sample_id']]['content_tokens'],newindex[r['sample_id']]['audio_seconds']) for r in rows if r['modality']=='tts']
    assert a==b and len(set(a))==1,('Audio structural lengths differ',set(a),set(b))
    selected=json.loads((PARENT/'analysis/validation_selected_layers.json').read_text())
    metrics=[]
    tr=np.where(split=='train')[0];va=np.where(split=='validation')[0];te=np.where(split=='test')[0]
    for view,layer in selected.items():
        vi=['anchor','content_mean'].index(view)
        A=old[:,layer,vi,:].astype(np.float32);B=new[:,layer,vi,:].astype(np.float32)
        for normalize in ['raw','unit']:
            if normalize=='unit':
                A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
                B=B/np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
            X=np.concatenate([A,B]);cm=np.concatenate([concept,concept]);mm=np.concatenate([mode,mode])
            for task,y in [('modality',mm),('concept',cm)]:
                score,_=base.probe(X,y,tr,va,te+n)
                metrics.append(dict(view=view,layer=layer,normalization=normalize,task=task,**score))
    (ROOT/'analysis/cross_condition.json').write_text(json.dumps(metrics,indent=2)+'\n')
    newmetrics=json.loads((ROOT/'analysis/metrics.json').read_text())
    lines=['# v008 結果：固定audio路徑的總長度','',
           '與v006完全相同的配對與split；真實聲音及TTS僅末尾補零到相同總長度。文字activation原樣重用。這版沒有改模型權重或增加adapter。','',
           f'資料稽核：兩種audio各324筆的(input tokens, content tokens, audio seconds)全部相同：`{a[0]}`。文字activation逐值一致。仍未控制活動聲音長度與頻譜，因此不能稱消除所有模態線索。','',
           '以下位置由v006的validation選定，未在這版test挑最佳層。','',
           '| 位置 | 固定長度資料內sound/TTS分類 | 固定長度九概念分類 | 原資料訓練→padding test概念分類 |','|---|---:|---:|---:|']
    for view,layer in selected.items():
        p=next(r for r in newmetrics if r['task']=='modality_pairwise' and r['layer']==layer and r['view']==view and r['normalization']=='raw' and (r['modality_a'],r['modality_b'])==(0,2))
        c=next(r for r in newmetrics if r['task']=='concept_all' and r['layer']==layer and r['view']==view and r['normalization']=='raw')
        transfer=next(r for r in metrics if r['task']=='concept' and r['layer']==layer and r['view']==view and r['normalization']=='raw')
        lines.append(f'| {view} L{layer} | {100*p["test_balanced_accuracy"]:.2f}% | {100*c["test_balanced_accuracy"]:.2f}% | {100*transfer["test_balanced_accuracy"]:.2f}% |')
    lines += ['', '## 解讀邊界','',
        '若sound/TTS仍可分，表示結果不只依賴不同總token數／anchor位置；不表示它們沒有共同語意，也不表示可分性造成推理差距。原訓練probe的跨條件概念表現可檢查內容讀出是否對padding穩定，但不能保證每個任務資訊都保留。','',
        '完整數據及圖在analysis/，兩種normalization與所有層都保留。原v006的test已被觀察過，因此這是同資料上的控制實驗，沒有冒稱全新獨立驗證。後續行為影響需另跑新版本。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':main()
