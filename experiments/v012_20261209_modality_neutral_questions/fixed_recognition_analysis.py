#!/usr/bin/env python3
"""Dated supplementary analysis. Never alter original predictions or summary."""
import json,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v012_summary',ROOT/'analyze.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
old=list(map(json.loads,(ROOT.parent/'v007_20261209_trimodal_reasoning/predictions.jsonl').read_text().splitlines()))
by={}
for r in old:
    if r['split']=='test':by.setdefault(r['pair_id'],[]).append(r)
selected=sorted(k for k,v in by.items() if len(v)==3 and all(r['recognition']['correct'] for r in v))
assert len(selected)==50
pred=list(map(json.loads,(ROOT/'predictions.jsonl').read_text().splitlines()))
lookup={(r['pair_id'],r['modality'],r['variant']):r for r in pred if not r['sample_id'].endswith('_question_only')}
result=dict(date='2026-12-09',selection='v007 all three native recognition correct; fixed before v012 outcomes, post hoc supplementary subset',pair_ids=selected,n_pairs=50,by_modality={},gaps={})
values={};labels=[lookup[k,'text','rot0']['concept'] for k in selected]
for m in ['sound','text','tts']:
    per=np.array([np.mean([lookup[k,m,'rot'+str(j)]['correct'] for j in range(4)]) for k in selected]);values[m]=per
    result['by_modality'][m]=dict(correct=int(round(per.sum()*4)),n=200,accuracy=float(per.mean()),concept_cluster_ci=a.ci(per,labels))
for x,y in [('text','sound'),('text','tts'),('tts','sound')]:result['gaps'][x+'_vs_'+y]=dict(gap=float(np.mean(values[x]-values[y])),concept_cluster_ci=a.ci(values[x]-values[y],labels))
(ROOT/'fixed_recognition_summary.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# 2026-12-09 補充：固定三模態原辨識皆對的50配對','','使用v007既有辨識結果選50配對，再看v012中性題、四位置平均。這不是新資料，也沒有因知識正確與否重新挑例子；仍有條件化選擇偏差，九選一皆對不等於內部資訊等價。','','| 模態 | 正確／200 | 正確率 |','|---|---:|---:|']
for m,d in result['by_modality'].items():lines.append(f'| {m} | {d["correct"]}/200 | {d["accuracy"]:.1%} |')
for k,d in result['gaps'].items():lines+=['',f'{k}：{d["gap"]*100:.2f}pp，九概念群集描述性區間{d["concept_cluster_ci"]}。']
(ROOT/'FIXED_RECOGNITION.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
