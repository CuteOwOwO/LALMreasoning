#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'
MODES=['sound','text','tts']

def interval(values,concepts):
    values=np.asarray(values);concepts=np.asarray(concepts);groups=np.unique(concepts)
    sums=np.array([values[concepts==g].sum() for g in groups]);ns=np.array([np.sum(concepts==g) for g in groups])
    take=np.random.default_rng(20261209).integers(len(groups),size=(5000,len(groups)))
    return np.quantile(sums[take].sum(1)/ns[take].sum(1),[.025,.975]).tolist()

def main():
    rows=list(map(json.loads,(ROOT/'predictions.jsonl').read_text().splitlines()));assert len(rows)==972
    old={r['sample_id']:r for r in map(json.loads,(V7/'predictions.jsonl').read_text().splitlines())}
    rotation={(r['pair_id'],r['modality'],int(r['variant'][-1])):r for r in rows if r['variant'].startswith('rot')}
    padded={(r['pair_id'],r['modality'],r['task']):r for r in rows if r['variant']=='padded'}
    ids=sorted(set(r['pair_id'] for r in rows));assert len(ids)==54
    means={};summary={'rotations':{},'rotation_gaps':{},'padding':{}};changed=[]
    report=['# v010 結果：選項位置與末尾靜音控制','',
        '固定原test54配對。四種循環排列讓每題正確內容各出現在a/b/c/d一次；rotation0與不變的文字padding條件引用v007，其他條件真實生成。這不是972個獨立樣本。','',
        '## 四位置平均','',
        '| 模態 | 正確／216排列 | 54題中四排列全對 | 四排列答案內容不變 | 格式失敗 |','|---|---:|---:|---:|---:|']
    for mode in MODES:
        allrows=[rotation[k,mode,j] for k in ids for j in range(4)]
        correctall=0;stable=0;values=[]
        for k in ids:
            rs=[rotation[k,mode,j] for j in range(4)]
            preds=[(ord(r['prediction'])-97+j)%4 if r['prediction'] is not None else None for j,r in enumerate(rs)]
            stable+=len(set(preds))==1 and preds[0] is not None
            correctall+=all(r['correct'] for r in rs);values.append(np.mean([r['correct'] for r in rs]))
        means[mode]=np.array(values)
        d=dict(correct=sum(r['correct'] for r in allrows),n=216,all_rotations_correct=int(correctall),
               same_answer_content_all_four=int(stable),unparsed=sum(r['prediction'] is None for r in allrows),
               truncated=sum(r['hit_token_limit'] for r in allrows))
        summary['rotations'][mode]=d
        report.append(f'| {mode} | {d["correct"]}/216 | {correctall}/54 | {stable}/54 | {d["unparsed"]} |')
    concepts=[rotation[k,'text',0]['concept'] for k in ids]
    for a,b in [('text','sound'),('text','tts'),('tts','sound')]:
        diff=means[a]-means[b]
        d=dict(mean_accuracy_gap=float(diff.mean()),concept_cluster_ci=interval(diff,concepts),
               pairs_a_better=int(np.sum(diff>0)),pairs_b_better=int(np.sum(diff<0)))
        summary['rotation_gaps'][a+'_vs_'+b]=d
        report += ['',f'{a}−{b} 四位置平均gap={100*d["mean_accuracy_gap"]:.2f}pp，概念群集區間={d["concept_cluster_ci"]}；前者較好的base pairs {d["pairs_a_better"]}、反向 {d["pairs_b_better"]}。']
    report += ['', '## 同一聲音末尾補至17秒','',
        '| 模態 | 原辨識→padding辨識 | 原知識→padding知識 | 知識救回／傷害 |','|---|---:|---:|---:|']
    for mode in MODES:
        original_rec=[old[k+'_'+mode]['recognition'] for k in ids]
        padrec=[padded[k,mode,'recognition'] for k in ids]
        original=[rotation[k,mode,0] for k in ids];padreason=[padded[k,mode,'reasoning'] for k in ids]
        diff=np.array([int(b['correct'])-int(a['correct']) for a,b in zip(original,padreason)])
        d=dict(original_recognition_correct=sum(r['correct'] for r in original_rec),
               padded_recognition_correct=sum(r['correct'] for r in padrec),original_reasoning_correct=sum(r['correct'] for r in original),
               padded_reasoning_correct=sum(r['correct'] for r in padreason),rescues=int(np.sum(diff==1)),harms=int(np.sum(diff==-1)),
               concept_cluster_gap_ci=interval(diff,concepts),n=54)
        summary['padding'][mode]=d
        report.append(f'| {mode} | {d["original_recognition_correct"]}→{d["padded_recognition_correct"]} /54 | {d["original_reasoning_correct"]}→{d["padded_reasoning_correct"]} /54 | {d["rescues"]}/{d["harms"]} |')
        for k,a,b in zip(ids,original,padreason):
            if a['prediction']!=b['prediction']:changed.append(dict(pair_id=k,modality=mode,original=a,padded=b))
    assert summary['padding']['text']['rescues']==summary['padding']['text']['harms']==0
    report += ['', '## 解讀邊界','',
        '四位置平均後若仍有文字／audio差距，表示這個結果不完全由單一原始選項位置構成；不代表所有答案格式與解題成本已控制。答案內容跨排列不穩定，也說明對此模型不宜把一次答對當作穩定能力。','',
        'Padding保留原音訊，但新增audio tokens、靜音及改變問題位置；即使辨識或prefix probe保持，作答變化仍不能唯一歸因於推理可用性。這是有明確輸入干預的敏感性檢查，需進一步分解因素。','',
        '固定原test已被前版分析過，因此這些是探索性控制。54個base pairs、九概念，四排列及三模態不是新的獨立錄音來源。所有原始回答／gold映射在manifest與predictions，摘要與全部padding答案變化在summary.json及padding_changed_answers.jsonl。']
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (ROOT/'padding_changed_answers.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in changed))
    (ROOT/'REPORT.md').write_text('\n'.join(report)+'\n');print('\n'.join(report))

if __name__=='__main__':main()
