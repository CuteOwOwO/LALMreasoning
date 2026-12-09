#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
V10=ROOT.parent/'v010_20261209_answer_position_padding_controls'
MODES=['sound','text','tts']

def ci(values,labels):
    values=np.asarray(values);labels=np.asarray(labels);groups=np.unique(labels)
    sums=np.array([values[labels==g].sum() for g in groups]);ns=np.array([sum(labels==g) for g in groups])
    take=np.random.default_rng(20261209).integers(len(groups),size=(5000,len(groups)))
    return np.quantile(sums[take].sum(1)/ns[take].sum(1),[.025,.975]).tolist()

def main():
    allrows=list(map(json.loads,(ROOT/'predictions.jsonl').read_text().splitlines()));assert len(allrows)==864
    mainrows=[r for r in allrows if not r['sample_id'].endswith('_question_only')]
    only=[r for r in allrows if r['sample_id'].endswith('_question_only')]
    original={(r['pair_id'],r['modality'],r['variant']):r for r in map(json.loads,(V10/'predictions.jsonl').read_text().splitlines()) if r['variant'].startswith('rot')}
    neutral={(r['pair_id'],r['modality'],r['variant']):r for r in mainrows}
    ids=sorted(set(r['pair_id'] for r in mainrows));assert len(ids)==54
    concepts=[neutral[k,'text','rot0']['concept'] for k in ids]
    summary={'by_modality':{},'gaps':{},'question_only':dict(n=len(only),reference_hits=sum(r['correct'] for r in only),
             unparsed=sum(r['prediction'] is None for r in only))}
    oldmean={};newmean={}
    report=['# v012 結果：改成模態中性題幹','',
        '題目改寫在觀察原test後提出，屬探索性控制。輸入表示、選項與標註保持，648條件完整重新生成；另有216個無動物資訊的question-only先驗條件。','',
        '| 模態 | 原題正確／216 | 中性題正確／216 | 改寫救回／傷害 | 中性題格式失敗 |','|---|---:|---:|---:|---:|']
    for mode in MODES:
        old=[];new=[];perold=[];pernew=[]
        for k in ids:
            oldpair=[];newpair=[]
            for j in range(4):
                a=original[k,mode,'rot'+str(j)];b=neutral[k,mode,'rot'+str(j)]
                assert a['gold']==b['gold']
                old.append(a);new.append(b);oldpair.append(a['correct']);newpair.append(b['correct'])
            perold.append(np.mean(oldpair));pernew.append(np.mean(newpair))
        oldmean[mode]=np.array(perold);newmean[mode]=np.array(pernew)
        d=dict(n=216,original_correct=sum(r['correct'] for r in old),neutral_correct=sum(r['correct'] for r in new),
               rescues=sum(not a['correct'] and b['correct'] for a,b in zip(old,new)),
               harms=sum(a['correct'] and not b['correct'] for a,b in zip(old,new)),
               unparsed=sum(r['prediction'] is None for r in new),truncated=sum(r['hit_token_limit'] for r in new),
               rewrite_gap=float(np.mean(newmean[mode]-oldmean[mode])),rewrite_gap_ci=ci(newmean[mode]-oldmean[mode],concepts))
        summary['by_modality'][mode]=d
        report.append(f'| {mode} | {d["original_correct"]}/216 | {d["neutral_correct"]}/216 | {d["rescues"]}/{d["harms"]} | {d["unparsed"]} |')
    for a,b in [('text','sound'),('text','tts'),('tts','sound')]:
        d=dict(original_gap=float(np.mean(oldmean[a]-oldmean[b])),neutral_gap=float(np.mean(newmean[a]-newmean[b])),
               neutral_concept_cluster_ci=ci(newmean[a]-newmean[b],concepts))
        summary['gaps'][a+'_vs_'+b]=d
        report += ['',f'{a}−{b} 四位置平均gap：原題{100*d["original_gap"]:.2f}pp → 中性題{100*d["neutral_gap"]:.2f}pp；中性題概念群集區間{d["neutral_concept_cluster_ci"]}。']
    q=summary['question_only']
    report += ['',f'Question-only：參考標註命中{q["reference_hits"]}/{q["n"]}，格式失敗{q["unparsed"]}。此條件缺少動物資訊，這不是任務能力或語意等價對照，只呈現題目／選項先驗與可能拒答。','',
        '## 解讀','',
        '如果中性題縮小模態差距，原有差異有提示／指涉依賴，不能全部歸給embedding固有推理能力；若仍有差距，也沒有排除格式、實際解碼計算量、訓練分布等其他原因。共同preamble仍相同，原知識標註未被重新人工驗證。','',
        '同一輸入prefix完全不變而改了問題，就能測不同讀取條件；所以我們研究的是表示×問題×模型的可用性。v006的modality分類100%本身無法決定哪種問題一定解得好。','',
        'base pair54、九概念。四排列不可當216個獨立錄音；群集區間只作描述性不確定性，尚無外部資料／其他模型泛化證據。stem_mapping與manifest可逐題審查是否保留原意。']
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(ROOT/'REPORT.md').write_text('\n'.join(report)+'\n');print('\n'.join(report))

if __name__=='__main__':main()
