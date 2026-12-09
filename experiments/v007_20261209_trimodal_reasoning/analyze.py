#!/usr/bin/env python3
"""Paired full-generation analysis and link to independently fit prefix probes."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'v006_20261209_trimodal_geometry'
MODES=['sound','text','tts']
NAMES={'sound':'真實聲音','text':'文字','tts':'TTS'}

def main():
    entries=list(map(json.loads,(ROOT/'predictions.jsonl').read_text().splitlines()))
    assert len(entries)==972
    assert json.loads((ROOT/'metadata.json').read_text())['status']=='complete'
    pairs={}
    for row in entries:pairs.setdefault(row['pair_id'],{})[row['modality']]=row
    assert len(pairs)==324 and all(set(x)==set(MODES) for x in pairs.values())
    selection=json.loads((PARENT/'analysis/validation_selected_layers.json').read_text())
    content={view:{} for view in selection}
    for line in (PARENT/'analysis/predictions.jsonl').open():
        r=json.loads(line);view=r['view']
        if r['task']=='concept_all' and r['normalization']=='raw' and r['layer']==selection[view]:
            for x in r['samples']:content[view][x['sample_id']]=x['gold']==x['pred']
    def paired(ids,a,b,condition='direct_reasoning'):
        diff=np.array([int(pairs[k][a][condition]['correct'])-int(pairs[k][b][condition]['correct']) for k in ids])
        concepts=np.array([pairs[k]['text']['concept'] for k in ids]);groups=np.unique(concepts)
        wins=sum(d==1 for d in diff);losses=sum(d==-1 for d in diff)
        interval=None
        if len(groups)>1:
            sums=np.array([diff[concepts==g].sum() for g in groups]);counts=np.array([np.sum(concepts==g) for g in groups])
            take=np.random.default_rng(20261209).integers(len(groups),size=(5000,len(groups)))
            delta=sums[take].sum(1)/counts[take].sum(1)
            interval=np.quantile(delta,[.025,.975]).tolist()
        return dict(n=len(ids),a_only_correct=int(wins),b_only_correct=int(losses),
                    a_accuracy=float(np.mean([pairs[k][a][condition]['correct'] for k in ids])) if ids else None,
                    b_accuracy=float(np.mean([pairs[k][b][condition]['correct'] for k in ids])) if ids else None,
                    concept_cluster_gap_ci=interval,n_concept_clusters=len(groups),
                    fixed_item_mcnemar_p=float(binomtest(int(wins),int(wins+losses),.5).pvalue) if wins+losses else 1.)
    result={};examples=[]
    for split in ['all','train','validation','test']:
        ids=[k for k,v in pairs.items() if split=='all' or v['text']['split']==split]
        subsets={'all_pairs':ids,'all_modalities_native_recognition_correct':[k for k in ids if all(pairs[k][m]['recognition']['correct'] for m in MODES)]}
        if split=='test':
            for view,lookup in content.items():
                subsets['all_modalities_prefix_probe_correct_'+view]=[k for k in ids if all(lookup.get(pairs[k][m]['sample_id'],False) for m in MODES)]
        scores={}
        for name,chosen in subsets.items():
            scores[name]=dict(n=len(chosen),modes={},paired={})
            for mode in MODES:
                scores[name]['modes'][mode]={}
                for task in ['recognition','direct_reasoning','self_recoded_reasoning']:
                    rs=[pairs[k][mode][task] for k in chosen]
                    scores[name]['modes'][mode][task]=dict(n=len(rs),correct=sum(x['correct'] for x in rs),
                        unparsed=sum(x['prediction'] is None for x in rs),truncated=sum(x.get('hit_token_limit',False) for x in rs))
            for a,b in [('text','sound'),('text','tts'),('tts','sound')]:scores[name]['paired'][a+'_vs_'+b]=paired(chosen,a,b)
        result[split]=scores
        if split=='test':
            for k in ids:
                p=pairs[k]
                if p['text']['direct_reasoning']['correct'] and not p['sound']['direct_reasoning']['correct']:
                    examples.append(dict(pair_id=k,concept=p['text']['concept'],question=p['text']['question'],
                        native_recognition_all=all(p[m]['recognition']['correct'] for m in MODES),
                        prefix_probe_correct={v:all(lookup.get(p[m]['sample_id'],False) for m in MODES) for v,lookup in content.items()},
                        responses={m:{task:p[m][task] for task in ['recognition','direct_reasoning','self_recoded_reasoning']} for m in MODES}))
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'test_text_correct_sound_wrong.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in examples))
    lines=['# v007 結果：同概念三模態的原生辨識與知識問答','',
           '模型／資料／提示見README。完整972輸入、324配對，各有辨識與原SAKURA知識題生成；另外有自辨識後重編碼條件。這不是新的獨立SAKURA重現，因為共用中性anchor及明確命名／自然聲音提示。','']
    for split in ['all','test']:
        for subset in ['all_pairs','all_modalities_native_recognition_correct']+([k for k in result[split] if k.startswith('all_modalities_prefix_probe')] if split=='test' else []):
            r=result[split][subset];lines += [f'## {split} / {subset}（{r["n"]}配對）','',
                '| 來源 | 辨識對 | 直接知識問答對 | 自辨識→文字問答對 | 問答格式失敗 | 問答截斷 |','|---|---:|---:|---:|---:|---:|']
            for m in MODES:
                d=r['modes'][m];lines.append(f'| {NAMES[m]} | {d["recognition"]["correct"]}/{r["n"]} | {d["direct_reasoning"]["correct"]}/{r["n"]} | {d["self_recoded_reasoning"]["correct"]}/{r["n"]} | {d["direct_reasoning"]["unparsed"]} | {d["direct_reasoning"]["truncated"]} |')
            for tag,p in r['paired'].items():
                lines += ['',f'{tag}：前者對／後者錯 {p["a_only_correct"]}，反向 {p["b_only_correct"]}；概念群集gap區間 {p["concept_cluster_gap_ci"]}。']
            lines.append('')
    lines += ['## 解讀邊界','',
        '分類器可讀出動物名稱與原生模型自己能辨識，是不同測量；即使兩者成功，也不證明在每個問題的原生運行中有完全等價資訊或相同演算法。若在固定prefix-probe全對子集仍有知識題落差，僅支持本資料中「問題前動物概念可讀與後續答案不同」並存。','',
        '自辨識後重編碼使用模型自己的預測，不用標註填答案，但多一次辨識並改變表示、長度、運算與格式，改善不是純幾何或唯一機制證明。文字描述只給類別、真實聲音有額外資訊；題目及標註可能有歧義。','',
        '主分析保留所有pair，並另外報先前固定辨識／probe成功子集；條件篩選可能帶來選擇偏差。test每模態54筆、僅九概念，原始錄音來源獨立性尚未證實。McNemar數值保存在summary.json，僅為固定題組的探索性檢定，不處理來源群集依賴；報告主要看配對次數與概念bootstrap，而不以小p值宣稱一般機制。','',
        '## 可核對資料','',
        '`predictions.jsonl`保存全部生成、token IDs、解析結果及cache來源；`summary.json`保存所有split與配對指標。`test_text_correct_sound_wrong.jsonl`列出全部test文字對／聲音錯的配對，沒有只挑漂亮案例。','',
        '未將任何adapter／主模型權重訓練；後續因果干預必須開新版本。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result['test'],indent=2))

if __name__=='__main__':main()
