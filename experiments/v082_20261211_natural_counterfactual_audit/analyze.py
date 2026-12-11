import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;V81=next(HERE.parent.glob('v081_*'));sys.path.insert(0,str(V81))
from common import bank,KEYS,MODES,write,sha
from analyze import prob,match,gates

def rec(d):
    sig=[];full=[];odds=[];ok=True
    for q in bank(d['query_category'])[:2]:
        z=d['answers'][q['id']];p=prob(z['logits']);g=q['order'].index(d['category'])
        # Match coordinate order to the current query; correct class stays index0
        # for original points, as in v081.
        cs=bank(d['query_category'])[0]['order'];order=[q['order'].index(c) for c in cs]
        sig.append(p[order]);full.append(z['full'][g]);odds.append(np.log(max(p[g],1e-12)/max(1-p[g],1e-12)))
        ok=ok and int(p.argmax())==g and p[g]>=.75
    return dict(sig=np.array(sig),full=np.array(full),odds=np.array(odds),recognized=bool(ok),free_ok=d['named']==[d['category']])

def margins(d,e):
    original=d['query_category']==d['category'];vals=[]
    for inv in (0,1):
        z=d['answers'][f'u{e}_{inv}']['logits'];gold=inv if original else 1-inv
        vals.append(float(z[gold]-z[1-gold]))
    return vals

def main():
    rows={p.stem:json.loads(p.read_text()) for p in HERE.glob('shard*/*.json')
          if p.stem not in ('runtime','progress','complete','controls')}
    assert len(rows)==600,len(rows)
    controls={}
    for i in range(3):
        assert (HERE/f'shard{i}'/'complete.json').exists()
        for k,v in json.loads((HERE/f'shard{i}'/'controls.json').read_text()).items():
            if k in controls:
                # Minor batch numeric variations across shards are retained in raw files.
                continue
            controls[k]=v
    prior,old_report=gates();accepted={};control_scores={}
    for c in KEYS:
        ds=[v for k,v in controls.items() if v['query_category']==c]
        assert len(ds)==4
        rates=[float(np.mean([np.mean(np.array(margins(d,e))>0) for d in ds])) for e in range(4)]
        control_scores[c]=rates;accepted[c]=[e for e in prior[c] if rates[e]>=.9]
    per_mode={};paired={};examples=[]
    for mode in MODES:
        selected=[r for r in rows.values() if r['mode']==mode]
        scores=[];joint=[];D=[];all_named=0;both_recognized=0;control_qualified=0
        for r in selected:
            a,b=r['raw']['original'],r['raw']['swapped'];c=a['query_category']
            es=[e for e in accepted[c] if e>=2]
            if not es:continue
            control_qualified+=1
            rr=[rec(a),rec(b)]
            if all(x['free_ok'] for x in rr):all_named+=1
            if all(x['recognized'] and x['free_ok'] for x in rr):both_recognized+=1
            for e in es:
                ms=np.array(margins(a,e)+margins(b,e))
                scores.extend((ms>0).astype(float)+.5*(ms==0));joint.append(bool((ms>0).all()));D.append(float(ms.mean()))
        per_mode[mode]=dict(n=len(selected),control_qualified=control_qualified,
             both_freely_named=all_named,both_recognized=both_recognized,
             four_cell_accuracy=float(np.mean(scores)),all_four_correct=float(np.mean(joint)),
             D=float(np.mean(D)),decisions=len(scores))
    # Original cross-route pairs were selected exclusively by BF16 recognition.
    old=json.loads((V81/'summary.json').read_text())
    for ma,mb in [('sound','text'),('sound','tts'),('text','tts')]:
        tag=ma+'_vs_'+mb;records=[];n=0;flips=0;robust=0;matched=0
        for p in old['matched'][tag]['records']:
            ia,ib=p['a'],p['b'];a=rows[ia]['raw']['original'];b=rows[ib]['raw']['original'];c=a['query_category']
            es=[e for e in accepted[c] if e>=2]
            if not es:continue
            n+=1;ra,rb=rec(a),rec(b)
            if not match(ra,rb):continue
            matched+=1
            for e in es:
                va,vb=np.array(margins(a,e)),np.array(margins(b,e))
                f=va*vb<0;strong=f&(abs(va)>.25)&(abs(vb)>.25)
                flips+=int(f.sum());robust+=int(strong.sum())
                for inv in np.flatnonzero(strong):
                    examples.append(dict(a=ia,b=ib,category=c,program=e,inverse=int(inv),
                       a_free=a['free'],b_free=b['free'],a_margin=float(va[inv]),b_margin=float(vb[inv]),
                       a_recognition=ra['sig'][:,0].tolist(),b_recognition=rb['sig'][:,0].tolist(),
                       prompt=bank(c)[2+2*e+int(inv)]['prompt']))
            records.append(dict(a=ia,b=ib))
        paired[tag]=dict(bf16_preselected=n,fp32_still_matched=matched,flips=flips,robust_flips=robust,records=records)
    # Conservative dependence inventory: connected components of any reused audio source.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    for r in rows.values():parent[find(r['source'])]=find(r['other_source'])
    groups=defaultdict(set)
    for s in parent:groups[find(s)].add(s)
    write(HERE/'summary.json',dict(status='complete',n=len(rows),natural_input_query_combinations=1200,
       gates=accepted,control_rates=control_scores,per_mode=per_mode,paired=paired,examples=examples,
       independent_source_components=len(groups),component_sizes=sorted(map(len,groups.values()),reverse=True),
       limitations=['Descriptive same-data audit; no independent benchmark.',
                    'Only decoder and LM head are FP32; prefixes and audio tower keep original BF16 values.',
                    'Four-cell cases reuse sources; connected components may be few.'],
       hashes={str(p):sha(p) for p in [Path(__file__),V81/'summary.json',HERE/'README.md']}))
    text=['# v082 自然輸入交換與 FP32 複核結果','',
       '600個固定題幹／輸入路徑組，分別放入真實兩類輸入，共1200種輸入與題組的組合。未更改 latent 或權重；decoder與LM head使用FP32。','',
       '| 路徑 | 兩事件都辨識且自由描述命中 | 四格決策準確率 | 四格全對率 | D |','|---|---:|---:|---:|---:|']
    for m,d in per_mode.items():text.append(f'| {m} | {d["both_recognized"]}/{d["control_qualified"]} | {100*d["four_cell_accuracy"]:.2f}% | {100*d["all_four_correct"]:.2f}% | {d["D"]:.3f} |')
    text+=['','若不隨輸入改答案，四格不可能全對。這排除部分題幹／姓名先驗，不能證明完整資訊等價。上表準確率包含未辨識成功的組，不能用來單獨比較推理。','',
        '| 比較 | BF16辨識預選 | FP32仍嚴配 | 翻轉 | 強翻轉 |','|---|---:|---:|---:|---:|']
    for k,d in paired.items():text.append(f'| {k} | {d["bf16_preselected"]} | {d["fp32_still_matched"]} | {d["flips"]} | {d["robust_flips"]} |')
    text+=['','所有數字都屬既有資料上的複核。來源共享的連通群聚數為'+str(len(groups))+'，因此不把600組當600個獨立實驗計算顯著性。',
       '', '強翻轉兩邊都必須 |margin|>.25，原始辨識與自由描述仍通過。重要案例仍需人工確認 caption／描述與真實音訊，不能由詞典獨自證明語意等價。',
       '', '[完整結果與案例](summary.json)']
    (HERE/'RESULTS.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(dict(per_mode=per_mode,paired={k:{a:v[a] for a in ('bf16_preselected','fp32_still_matched','flips','robust_flips')} for k,v in paired.items()}),indent=2))

if __name__=='__main__':main()
