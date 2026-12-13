"""Read only v081. Reconstruct ties and freeze the current-ability covariates."""
from build import ROOT, V81, build, sha, json
from collections import Counter
from itertools import combinations
import numpy as np

def write_once(name,obj):
    raw=json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n'
    path=ROOT/name
    if path.exists():
        assert path.read_text()==raw
    else:
        with path.open('x') as f:
            f.write(raw)

def score(z,k):
    v=np.array(z,dtype=float)
    odds=v[k]-np.logaddexp.reduce(np.delete(v,k))
    return float(odds)

def main():
    path=V81/'summary.json'
    assert sha(path)=='7cbdbe15026a4031b0d88ba476093922b2b5f3e8839422edf1cdf37dea23c1dd'
    pairs=json.loads(path.read_bytes())['matched']['cross_record_sound']['records']
    files={p.stem:p for p in V81.glob('shard*/*_sound.json')}
    hashes={}
    def read(key):
        file=files[key]
        hashes[str(file.relative_to(V81))]=sha(file)
        return json.loads(file.read_bytes())
    counts=Counter()
    per_pair=[]
    for pair in pairs:
        a,b=[read(pair[k]) for k in ('a','b')]
        trials=[]
        for e in pair['programs']:
            for inv in [0,1]:
                u,v=[score(r['answers'][f'u{e}_{inv}']['logits'],inv) for r in (a,b)]
                group=('tie' if u*v==0 else 'opposite' if u*v<0 else 'right' if u>0 else 'wrong')
                counts[group]+=1
                trials.append(dict(group=group,margin=[u,v]))
        per_pair.append(dict(ids=[pair['a'],pair['b']],trials=trials))
    assert len(pairs)==50 and sum(counts.values())==192 and counts['opposite']==4
    audit=dict(counts=counts,all_correct=sum(all(t['group']=='right' for t in p['trials']) for p in per_pair),
               max_tv_under_05=sum(p['max_answer_tv']<=.05 for p in pairs),pairs=per_pair)
    print(counts,audit['all_correct'],audit['max_tv_under_05'])
    write_once('audit81.json',audit)
    seen={c['source'] for b in json.loads(next(ROOT.parent.glob('v179_*/manifest.json')).read_bytes()) for c in b['clips']}
    features={}
    for block in build():
        if block['mode']!='sound':
            continue
        c=block['clips'][0]
        d=read(c['id']+'_sound')
        assert d['category']==c['category'] and d['source']==c['source']
        scores=[score(d['answers'][f'r{k}']['logits'],3*k) for k in (0,1)]
        utility=[score(d['answers'][f'u{e}_{i}']['logits'],i) for e in range(4) for i in range(2)]
        features[c['id']]=dict(old_rec=float(np.mean(scores)),old_min=min(scores),
            old_utility=float(np.mean(utility)),old_free=d['named']==[c['category']],seen=c['source'] in seen)
    assert len(features)==154 and sum(d['seen'] for d in features.values())==24
    write_once('features.json',dict(features=features,hashes=hashes))

if __name__=='__main__':
    main()
