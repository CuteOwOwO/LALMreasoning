#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'

def main():
    rows=list(map(json.loads,(ROOT/'test.jsonl').read_text().splitlines()))
    old={r['sample_id']:r for r in map(json.loads,(V7/'predictions.jsonl').read_text().splitlines())}
    meta=json.loads((ROOT/'metadata.json').read_text());assert meta['status']=='complete'
    results={};report=['# v009 結果：training模態均值方向的因果擾動','',
        '方法、強度選擇與限制見README。模型權重凍結，方向只來自v006 training；強度只依validation辨識保留選擇，未依知識答案挑強度。','',
        '這個方向包含多種共同分量，不是已被識別的純模態變數。隨機方向只匹配大小，沒有獨立選擇最保留辨識的強度。','']
    def paired(base,condition):
        ids=sorted(set(base)&set(condition));diff=np.array([int(condition[k]['correct'])-int(base[k]['correct']) for k in ids]);concept=np.array([base[k]['concept'] for k in ids])
        groups=np.unique(concept);sums=np.array([diff[concept==g].sum() for g in groups]);ns=np.array([np.sum(concept==g) for g in groups])
        ci=None
        if len(groups)>1:
            t=np.random.default_rng(20261209).integers(len(groups),size=(5000,len(groups)))
            bs=sums[t].sum(1)/ns[t].sum(1);ci=np.quantile(bs,[.025,.975]).tolist()
        return dict(n=len(ids),rescues=int(np.sum(diff==1)),harms=int(np.sum(diff==-1)),
                    net_gain=int(diff.sum()),concept_cluster_gap_ci=ci)
    for mode in ['sound','tts']:
        subset=[r for r in rows if r['modality']==mode];conditions=sorted(set(r['condition'] for r in subset))
        baseline={task:{r['sample_id']:r for r in subset if r['condition']=='baseline' and r['task']==task} for task in ['recognition','reasoning']}
        mode_summary={'selection':meta['selection'][mode],'conditions':{}}
        mismatch={}
        for task,key in [('recognition','recognition'),('reasoning','direct_reasoning')]:
            mismatch[task]=dict(correctness=sum(r['correct']!=old[k][key]['correct'] for k,r in baseline[task].items()),
                                response=sum(r['response']!=old[k][key]['response'] for k,r in baseline[task].items()),n=len(baseline[task]))
        mode_summary['baseline_parity']=mismatch
        fixed={k for k,r in baseline['recognition'].items() if r['correct']}
        report += [f'## {mode}；選擇α={meta["selection"][mode]["selected_alpha"]}','',
            '| 條件 | 辨識對 | 知識題對 | 救回／弄錯（知識） |','|---|---:|---:|---:|']
        for cond in conditions:
            rec={r['sample_id']:r for r in subset if r['condition']==cond and r['task']=='recognition'}
            reason={r['sample_id']:r for r in subset if r['condition']==cond and r['task']=='reasoning'}
            delta=paired(baseline['reasoning'],reason)
            fixed_delta=paired({k:r for k,r in baseline['reasoning'].items() if k in fixed},{k:r for k,r in reason.items() if k in fixed})
            summary=dict(recognition_correct=sum(r['correct'] for r in rec.values()),reasoning_correct=sum(r['correct'] for r in reason.values()),
                         n=len(reason),unparsed=sum(r['prediction'] is None for r in reason.values()),
                         truncated=sum(r['hit_token_limit'] for r in reason.values()),reasoning_delta=delta,fixed_pre_recognition_delta=fixed_delta)
            mode_summary['conditions'][cond]=summary
            report.append(f'| {cond} | {summary["recognition_correct"]}/{summary["n"]} | {summary["reasoning_correct"]}/{summary["n"]} | {delta["rescues"]}/{delta["harms"]} |')
        report += ['',f'對照v007 baseline：{json.dumps(mismatch,ensure_ascii=False)}。','']
        results[mode]=mode_summary
    report += ['## 判讀','',
        '主要看均值擾動有沒有保留辨識，再看知識題變化。若概念辨識受傷，不能把知識題下降解釋為特定推理方向被破壞；若隨機方向也傷害辨識，均值優於隨機不夠證明它特別修復推理。','',
        '主模型沒有重新訓練，介入確實能測此向量對輸出的影響；但是自然模態差距的成因仍可能包括其他幾何、位置、格式及訓練分布。有效或無效都只限這個方向／位置／強度家族，不推廣到所有表示轉換。','',
        '固定原baseline辨識成功子集的配對救回／傷害與概念bootstrap在summary.json；test每來源54筆、九概念，音訊來源獨立性未證實。所有生成與token在records/，沒有以test效果重選α。']
    (ROOT/'summary.json').write_text(json.dumps(results,indent=2)+'\n');(ROOT/'REPORT.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report))

if __name__=='__main__':main()
