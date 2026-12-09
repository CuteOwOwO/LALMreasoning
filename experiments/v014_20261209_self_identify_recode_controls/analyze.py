#!/usr/bin/env python3
"""Paired analysis of fixed test. All conditions and failures retained."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'
V12=ROOT.parent/'v012_20261209_modality_neutral_questions'
CONDITIONS=['direct','self_text','audio_self','audio_generic','audio_rotated']
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def ci(values,groups):
    values=np.asarray(values,dtype=float);groups=np.asarray(groups);labels=np.unique(groups)
    if len(labels)<2:return None
    sums=np.array([values[groups==g].sum() for g in labels]);ns=np.array([sum(groups==g) for g in labels]);take=np.random.default_rng(20261209).integers(len(labels),size=(5000,len(labels)))
    return np.quantile(sums[take].sum(1)/ns[take].sum(1),[.025,.975]).tolist()
def main():
    meta=read(ROOT/'metadata.json');assert meta['status']=='complete'
    source=rows(ROOT/'manifest.jsonl');pred=rows(ROOT/'predictions.jsonl');assert len(pred)==len(source)==2160
    spec=importlib.util.spec_from_file_location('v7_parser',V7/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
    sourceby={r['case_id']:r for r in source};by={(r['pair_id'],r['modality'],r['variant'],r['condition']):r for r in pred};assert len(by)==2160
    for r in pred:
        assert v7.parse_answer(r['response'],'abcd')==r['prediction'];assert r['correct']==(r['prediction']==r['gold'])
        s=sourceby[r['case_id']]
        label=v7.CLASSES[ord(s['stage1_prediction'])-97] if s['stage1_prediction'] is not None else None
        assert r['inferred_concept']==label
        assert r['stage2_text']==s['stage2_text']
        disk=read(ROOT/'records'/(r['case_id']+'.json'));assert disk==r
    ids=sorted(set(r['pair_id'] for r in pred));assert len(ids)==54
    prior=rows(V7/'predictions.jsonl');old={}
    for r in prior:
        if r['split']=='test':old.setdefault(r['pair_id'],[]).append(r)
    fixed=sorted(k for k in ids if all(r['recognition']['correct'] for r in old[k]));assert len(fixed)==50
    original={r['case_id']:r for r in rows(V12/'predictions.jsonl')}
    for r in pred:
        if r['condition']=='direct':
            s=original[r['sample_id']+'_'+r['variant']]
            assert r['response']==s['response'] and r['output_token_ids']==s['output_token_ids'] and r['gold']==s['gold']
    result=dict(date='2026-12-09',status='complete',by_modality={},fixed_all_native_recognized={},recognition_correct_per_source={},stage1_errors={},audit=dict(predictions=len(pred),parser_and_raw_parity=True,all_50_native_recognized_ids=fixed),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    comparisons=[('self_text','direct'),('audio_self','audio_generic'),('audio_self','direct'),('audio_self','self_text'),('audio_rotated','audio_self'),('audio_generic','direct')]
    def summarize(mode,selected):
        labels=[next(r['concept'] for r in pred if r['pair_id']==k) for k in selected]
        output=dict(n_pairs=len(selected),conditions={},comparisons={});values={}
        for c in CONDITIONS:
            rr=[by[k,mode,'rot'+str(j),c] for k in selected for j in range(4)]
            per=np.array([np.mean([by[k,mode,'rot'+str(j),c]['correct'] for j in range(4)]) for k in selected]);values[c]=per
            input_tokens=[r['input_tokens'] for r in rr if 'input_tokens' in r]
            output['conditions'][c]=dict(n=len(rr),correct=sum(r['correct'] for r in rr),accuracy=float(per.mean()),unparsed=sum(r['prediction'] is None for r in rr),truncated=sum(r['hit_token_limit'] for r in rr),
                mean_stage2_input_tokens=float(np.mean(input_tokens)),mean_stage2_output_tokens=float(np.mean([len(r['output_token_ids']) for r in rr])),
                mean_stage1_input_tokens=0.0 if c=='direct' else float(np.mean([r['stage1_input_tokens'] for r in rr])),mean_stage1_output_tokens=0.0 if c=='direct' else float(np.mean([r['stage1_output_tokens'] for r in rr])))
            cost=output['conditions'][c];cost['mean_logical_total_input_tokens']=cost['mean_stage1_input_tokens']+cost['mean_stage2_input_tokens'];cost['mean_logical_total_output_tokens']=cost['mean_stage1_output_tokens']+cost['mean_stage2_output_tokens']
        for a,b in comparisons:
            diff=values[a]-values[b]
            ar=[by[k,mode,'rot'+str(j),a] for k in selected for j in range(4)];br=[by[k,mode,'rot'+str(j),b] for k in selected for j in range(4)]
            interval=ci(diff,labels)
            output['comparisons'][a+'_minus_'+b]=dict(gap=float(np.mean(diff)),concept_cluster_ci=interval,
                rescues=sum(x['correct'] and not y['correct'] for x,y in zip(ar,br)),harms=sum(not x['correct'] and y['correct'] for x,y in zip(ar,br)),
                changed_answers=sum(x['prediction']!=y['prediction'] for x,y in zip(ar,br)),paired_base_better=int(sum(diff>0)),paired_base_worse=int(sum(diff<0)),
                exploratory_signal='positive_interval' if interval and interval[0]>0 else 'negative_interval' if interval and interval[1]<0 else 'uncertain')
        return output
    for mode in ['sound','tts']:
        result['by_modality'][mode]=summarize(mode,ids);result['fixed_all_native_recognized'][mode]=summarize(mode,fixed)
        kept=[k for k in ids if by[k,mode,'rot0','direct']['stage1_correct']];result['recognition_correct_per_source'][mode]=summarize(mode,kept)
        error=[by[k,mode,'rot0','direct'] for k in ids if not by[k,mode,'rot0','direct']['stage1_correct']]
        result['stage1_errors'][mode]=[dict(pair_id=r['pair_id'],gold_concept=r['concept'],inferred=r['inferred_concept'],rotated=r['rotated_concept'],rotated_accidentally_true=r['rotated_concept']==r['concept']) for r in error]
    parity=read(ROOT/'parity_audit.json');assert len(parity)==36 and all(r['correctness_equal'] for r in parity)
    result['audit']['parity_correctness_mismatches']=sum(not r['correctness_equal'] for r in parity);result['audit']['parity_response_mismatches']=sum(not r['response_equal'] for r in parity)
    # Complete paired changes, including harms, not hand-selected examples.
    changes=[]
    for mode in ['sound','tts']:
        for k in ids:
            r0=by[k,mode,'rot0','direct'];scores={c:sum(by[k,mode,'rot'+str(j),c]['correct'] for j in range(4)) for c in CONDITIONS}
            if len(set(scores.values()))>1:changes.append(dict(pair_id=k,modality=mode,concept=r0['concept'],inferred=r0['inferred_concept'],stage1_correct=r0['stage1_correct'],four_rotation_correct=scores))
    (ROOT/'paired_changes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in changes))
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v014 結果：先辨識，再把辨識資訊交回模型','','同54test配對、sound/TTS兩來源、四種選項排列。第二階段中性題幹與選項固定；自辨識名稱來自v007九選一預測，不用gold修正。新輸入的名稱句統一，不把舊v007分數當本版結果。v012原文字128/216使用不同描述模板，不能把本版追平或超過這個數字解釋成純表示效應。','','18個辨識＋18個直接問答的重跑正確性不一致數：'+str(result['audit']['parity_correctness_mismatches'])+'；回應字串不一致數：'+str(result['audit']['parity_response_mismatches'])+'。direct432條件精確引用v012。','','## 全部配對','','| 音訊來源 | 第二階段 | 正確／216 | 正確率 | 格式失敗 | 截斷 |','|---|---|---:|---:|---:|---:|']
    for mode,d in result['by_modality'].items():
        for condition,s in d['conditions'].items():lines.append(f'| {mode} | {condition} | {s["correct"]}/216 | {s["accuracy"]:.1%} | {s["unparsed"]} | {s["truncated"]} |')
    lines+=['','self_text：只有預測名稱文字，丟掉audio；audio_self：保留audio加相同預測名稱；audio_generic：保留audio加不含種類的文字；audio_rotated：名稱按固定循環替換，不保證每筆都是錯誤種類。','','## 配對比較','','區間為九概念群集bootstrap的探索性描述性95%區間，沒有多重比較校正。四排列不是獨立錄音；差異區間跨0表示這批資料不確定，不等於等價。','','| 來源 | 前者−後者 | 差距pp | 群集區間pp | 救回／傷害（排列條件） |','|---|---|---:|---|---:|']
    for mode,d in result['by_modality'].items():
        for name,s in d['comparisons'].items():lines.append(f'| {mode} | {name} | {100*s["gap"]:.2f} | [{100*s["concept_cluster_ci"][0]:.2f}, {100*s["concept_cluster_ci"][1]:.2f}] | {s["rescues"]}/{s["harms"]} |')
    lines+=['','## 固定三種原輸入皆辨識正確的50配對','','| 來源 | direct／200 | self_text／200 | audio_self／200 | generic／200 | rotated／200 |','|---|---:|---:|---:|---:|---:|']
    for mode,d in result['fixed_all_native_recognized'].items():lines.append('| '+mode+' | '+' | '.join(str(d['conditions'][c]['correct']) for c in CONDITIONS)+' |')
    lines+=['','這個子集只按原辨識選擇、未按知識答案挑選，但仍有條件化偏差，不是資訊等價證明。每來源辨識成功子集及全部錯誤辨識保留在summary；rotated偶然等於真實類別的例子亦保留。','','## 成本與方法解讀','','第一階段辨識重用既有輸出，沒有假稱為本次新生成。第二階段是全新context，不帶第一輪歷史／KV；音訊保留與否由條件決定。除direct外各條件的邏輯成本都計第一階段（generic計入但丟棄其內容），input/output tokens分別在summary記錄，不能將不同長度稱為相同FLOPs。精確等價文字cache有provenance，不算獨立樣本。在三來源都辨識正確的固定50配對，self_text兩來源的名稱與問題相同，輸入因而完全相同；兩來源分數一致是預期結果，不能當兩次獨立重現。','','若self_text提升，只說明這個兩階段系統有效，不能唯一歸因於embedding幾何。audio_self是否勝過generic幫助區分具體名稱內容與額外文字；rotated造成改變只表示名稱提示影響答案，不代表已定位原生推理的內部變數。若保留audio會降低已給名稱後表現，仍同時改變token長度／位置／attention／格式，不能稱單一聲學干擾機制。','','沿用v012的已觀察test與原SAKURA知識標註；只有九概念、54配對、TTS單一test voice，原始錄音來源獨立性未知。題目先驗已知很強，不能稱為純推理benchmark；未做新資料／其他模型驗證。沒有訓練任何主模型或adapter。','','## 原始紀錄','','manifest保存每個實際條件及預測名稱來源；records與predictions保存完整生成；summary保存所有來源／子集／比較；paired_changes包含改善及退步。程式／source SHA、GPU snapshot、環境、實際新生成數及耗時見metadata，命令見README。']
    lines+=['','方法相關文獻與差異見[RELATED_WORK.md](RELATED_WORK.md)；它們支持這種中間概念介面的研究合理性，不代表本流程已具新穎性。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
