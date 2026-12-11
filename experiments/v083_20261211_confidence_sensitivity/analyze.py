import itertools
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;V81=next(HERE.parent.glob('v081_*'));V82=next(HERE.parent.glob('v082_*'))
sys.path.insert(0,str(V81))
from common import MODES,sha,write
from analyze import recognition,utility,gates,distance

def run(data,accepted):
    rec={k:recognition(d) for k,d in data.items()};out=[]
    ids=sorted({d['id'] for d in data.values() if d['fold']==5})
    for tv,odds,(ma,mb) in itertools.product((.01,.025,.05),(.25,.5,1.),itertools.combinations(MODES,2)):
        pairs=[];acc=[];sources=set();cs=set();flips=0;strong=0;mass_strong=0;examples=[];ncomp=0
        for ident in ids:
            ka,kb=ident+'_'+ma,ident+'_'+mb
            if ka not in data or kb not in data:continue
            a,b=data[ka],data[kb];ra,rb=rec[ka],rec[kb];c=a['category']
            es=[e for e in accepted[c] if e>=2]
            if len(accepted[c])<2 or not es:continue
            if not (ra['recognized'] and rb['recognized'] and ra['free_ok'] and rb['free_ok']):continue
            if distance(ra,rb)>tv or max(abs(ra['full']-rb['full']))>.05 or max(abs(ra['odds']-rb['odds']))>odds:continue
            u,v=utility(a,es),utility(b,es)
            f=u['margins']*v['margins']<0;s=f&(abs(u['margins'])>.25)&(abs(v['margins'])>.25)
            mass=(u['unconditional'][:,:2].sum(1)>=.9)&(v['unconditional'][:,:2].sum(1)>=.9)
            flips+=int(f.sum());strong+=int(s.sum());mass_strong+=int((s&mass).sum());ncomp+=len(f)
            acc.append(v['accuracy']-u['accuracy']);sources.add(a['source']);cs.add(c);pairs.append([ka,kb])
            for j in np.flatnonzero(s&mass):
                examples.append(dict(a=ka,b=kb,program=es[j//2],inverse=int(j%2),
                    a_prob=ra['sig'][:,0].tolist(),b_prob=rb['sig'][:,0].tolist(),
                    max_log_odds_delta=float(max(abs(ra['odds']-rb['odds']))),
                    a_margin=float(u['margins'][j]),b_margin=float(v['margins'][j])))
        out.append(dict(tv=tv,log_odds=odds,comparison=ma+'_vs_'+mb,n=len(pairs),sources=len(sources),concepts=len(cs),
             accuracy_delta=float(np.mean(acc)) if acc else None,comparisons=ncomp,flips=flips,strong_flips=strong,
             strong_with_name_mass_ge_09=mass_strong,pairs=pairs,examples=examples))
    return out

def main():
    raw={p.stem:json.loads(p.read_text()) for p in V81.glob('shard*/*.json')
          if p.stem not in ('runtime','progress','complete','pilot_complete')}
    accepted,_=gates();result={'BF16':run(raw,accepted)}
    if (V82/'summary.json').exists():
        accepted=json.loads((V82/'summary.json').read_text())['gates'];data={}
        for p in V82.glob('shard*/*.json'):
            if p.stem in ('runtime','progress','complete','controls'):continue
            r=json.loads(p.read_text());d=r['raw']['original'].copy()
            d.update(id=r['id'],mode=r['mode'],fold=5,source=r['source']);data[p.stem]=d
        assert len(data)==600
        result['FP32_decoder']=run(data,accepted)
    write(HERE/'summary.json',dict(status='complete' if 'FP32_decoder' in result else 'BF16_only',results=result,
        posthoc=True,hashes={str(p):sha(p) for p in [Path(__file__),HERE/'README.md',V81/'summary.json']+[V82/'summary.json'] if p.exists()}))
    text=['# v083 辨識匹配敏感度（事後分析）','',
       '不增加推論、不挑較有利的門檻取代 v081。姓名候選質量控制要求兩路兩個姓名的全詞表總機率均>=.9。','']
    for phase,rows in result.items():
        text+=['## '+phase,'','| TV上限 | log odds差上限 | 比較 | 嚴配對數 | 來源／概念 | 後者準確率差（百分點） | 翻轉 | 強翻轉 | 強且姓名質量>=.9 |','|---|---|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            delta='—' if r['accuracy_delta'] is None else f'{100*r["accuracy_delta"]:.2f}'
            text.append(f'| {r["tv"]} | {r["log_odds"]} | {r["comparison"]} | {r["n"]} | {r["sources"]}/{r["concepts"]} | {delta} | {r["flips"]}/{r["comparisons"]} | {r["strong_flips"]} | {r["strong_with_name_mass_ge_09"]} |')
    text+=['','不同門檻的配對重疊，不是獨立複現。嚴格門檻若使覆蓋崩潰，應報覆蓋不足；出現強例仍不證明所有語意或所有辨識問法等價。共享stochastic kernel的TV界限也不排除非線性 posterior 處理。',
           '', '[逐格配對與案例](summary.json)']
    (HERE/'RESULTS.md').write_text('\n'.join(text)+'\n')
    print(json.dumps({phase:[{k:r[k] for k in ('tv','log_odds','comparison','n','strong_flips','strong_with_name_mass_ge_09')}
          for r in rows if r['tv']==.01 and r['log_odds']==.25] for phase,rows in result.items()},indent=2))

if __name__=='__main__':main()
