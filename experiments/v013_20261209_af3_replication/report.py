#!/usr/bin/env python3
import json,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
V12=ROOT.parent/'v012_20261209_modality_neutral_questions'
spec=importlib.util.spec_from_file_location('v012_ci',V12/'analyze.py');v12=importlib.util.module_from_spec(spec);spec.loader.exec_module(v12)
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def main():
    meta=read(ROOT/'metadata.json');assert meta['status']=='complete'
    metrics=read(ROOT/'analysis/metrics.json');pred=rows(ROOT/'predictions.jsonl')
    result=dict(model=meta['model'],selected_probes={},recognition={},knowledge={},gaps={})
    lines=['# v013 結果：Audio Flamingo3 checkpoint複核','','使用同一972輸入、同split；保留AF3原生共同system prompt。沒有訓練／下載模型，沒有載入think adapter。兩模型語言骨幹都屬Qwen系譜，runtime和native system格式不同，這不是嚴格架構消融。','','## 問題前的表示','','每個audio輸入都驗證合併後embedding不同於靜態sound token，648項差異皆非零。checkpoint載入missing/unexpected/mismatched keys皆空。','', '| view | validation選層 | 9概念test | 3模態test | 單位向量3模態 | 長度/norm baseline |','|---|---:|---:|---:|---:|---:|']
    for view in ['anchor','content_mean']:
        candidates=[r for r in metrics if r['task']=='concept_all' and r['view']==view and r['normalization']=='raw']
        selected=max(candidates,key=lambda r:(r['validation_balanced_accuracy'],-r['layer']));layer=selected['layer']
        def get(task,norm):return next(r for r in metrics if r['task']==task and r['view']==view and r['layer']==layer and r['normalization']==norm)
        d=dict(layer=layer,concept=selected,modality=get('modality','raw'),unit_modality=get('modality','unit'),nuisance=get('modality_nuisance','covariates'));result['selected_probes'][view]=d
        lines.append(f'| {view} | {layer} | {selected["test_accuracy"]:.2%} | {d["modality"]["test_accuracy"]:.2%} | {d["unit_modality"]["test_accuracy"]:.2%} | {d["nuisance"]["test_accuracy"]:.2%} |')
        transfer=[r for r in metrics if r['task']=='concept_transfer' and r['view']==view and r['layer']==layer and r['normalization']=='raw'];result['selected_probes'][view]['raw_transfer']=transfer
    smoke=read(ROOT/'smoke.json');result['smoke']={m:dict(n=sum(r['modality']==m for r in smoke),correct=sum(r['correct'] for r in smoke if r['modality']==m)) for m in ['sound','text','tts']}
    lines+=['','## 原生辨識與中性問答','','Training每概念一配對的smoke：'+json.dumps(result['smoke'])+'。文字九題全對才開啟預定知識比較；沒有使用test選模型／題目。','','| 模態 | test九選一辨識／54 | 中性知識（過gate才跑） | 知識格式失敗 |','|---|---:|---:|---:|']
    knowledge=[r for r in pred if r['task']=='reasoning' and not r['sample_id'].endswith('_question_only')]
    rec={(r['pair_id'],r['modality']):r for r in pred if r['task']=='recognition'}
    ids=sorted(set(r['pair_id'] for r in knowledge));values={}
    for mode in ['sound','text','tts']:
        rr=[r for r in pred if r['task']=='recognition' and r['modality']==mode];kr=[r for r in knowledge if r['modality']==mode]
        result['recognition'][mode]=dict(n=len(rr),correct=sum(r['correct'] for r in rr))
        result['knowledge'][mode]=dict(n=len(kr),correct=sum(r['correct'] for r in kr),unparsed=sum(r['prediction'] is None for r in kr),truncated=sum(r['hit_token_limit'] for r in kr))
        score=f'{sum(r["correct"] for r in kr)}/{len(kr)}' if kr else '未執行'
        fmt=str(sum(r['prediction'] is None for r in kr)) if kr else '—'
        lines.append(f'| {mode} | {sum(r["correct"] for r in rr)}/54 | {score} | {fmt} |')
        values[mode]=np.array([np.mean([r['correct'] for r in kr if r['pair_id']==k]) for k in ids])
    if knowledge:
        labels=[next(r['concept'] for r in knowledge if r['pair_id']==k) for k in ids]
        for a,b in [('text','sound'),('text','tts'),('tts','sound')]:
            d=dict(gap=float(np.mean(values[a]-values[b])),concept_cluster_ci=v12.ci(values[a]-values[b],labels));result['gaps'][a+'_vs_'+b]=d;lines+=['',f'{a}−{b}：{100*d["gap"]:.2f}pp，九概念群集描述性區間{d["concept_cluster_ci"]}。']
        fixed=[k for k in ids if all(rec[k,m]['correct'] for m in ['sound','text','tts'])];result['native_all_recognized']=dict(n_pairs=len(fixed),pair_ids=fixed,by_modality={})
        for mode in ['sound','text','tts']:
            rr=[r for r in knowledge if r['modality']==mode and r['pair_id'] in fixed];result['native_all_recognized']['by_modality'][mode]=dict(n=len(rr),correct=sum(r['correct'] for r in rr))
        lines+=['','三模態native辨識皆對子集（事後描述，非資訊等價證明）：'+json.dumps(result['native_all_recognized']['by_modality'])+f'；{len(fixed)}配對。']
    else:lines+=['','文字smoke未過門檻，因此按事前規則未做知識比較，不以此模型否定模態現象。部分文字答案只有未閉合的(e或(f，也有明確把rooster回答成crow；不能把全部錯誤都稱為內容辨識失敗，更不能據此測純推理差距。原始回應與token見smoke.json。']
    only=[r for r in pred if r['sample_id'].endswith('_question_only')];result['question_only']=dict(n=len(only),reference_hits=sum(r['correct'] for r in only),unparsed=sum(r['prediction'] is None for r in only))
    lines+=['',('Question-only：'+json.dumps(result['question_only']) if only else 'Question-only：依gate未執行')+'。缺少動物資訊時的參考命中不是任務能力；同批題目在前模型已有先驗／標註限制。','','## 範圍與限制','','這一版只檢查第二個checkpoint是否重現觀察，不能藉分類成功宣稱表示等價或因果推理機制成立。類別只有九種、自然聲音只保證wave hash不同，原始錄音來源可能重疊；test模板與TTS voice雖保留，仍是同一資料家族。SAKURA知識題不等同純多步推理，未逐題重建知識標註。','','共同anchor第0層是固定token預期機率基線；全層曲線、cross-modal transfer、unseen-concept與permuted-label controls均在analysis/。probe alpha只用validation，選層同分取較早；不報最佳test層。','','![逐層probe](analysis/probe_curves.png)','','大型activation在本機`/mnt/local/i_Angus/lalm_reasoning/v013/features`，非可攜備份。features_index保存SHA。原始完整生成與token在records/，所有metadata與首次相容性失敗亦保留。']
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
