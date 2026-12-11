"""CPU-only audit of manifests, question balancing, split identity and artifacts."""
from collections import Counter,defaultdict
import json
import numpy as np
from common import *
from portable import load_vectors

def main():
    rows=json.loads((HERE/'manifest.json').read_text());sources=defaultdict(set)
    assert len(rows)==1000 and len({r['esc'] for r in rows})==1000
    assert len({r['phrase'] for r in rows})==1000
    assert Counter(r['category'] for r in rows)==Counter({k:40 for k in KEYS})
    for r in rows:
        sources[r['source']].add('train' if r['fold']<=3 else str(r['fold']))
        assert hashlib.sha256(r['phrase'].encode()).hexdigest()==r['text_sha256']
    assert max(map(len,sources.values()))==1
    for c in KEYS:
        b=bank(c)
        assert [q['gold'] for q in b[:2]]==[0,3]
        for e in range(4):
            pair=b[2+2*e:4+2*e]
            assert [q['gold'] for q in pair]==[0,1]
            assert all(DESCRIPTIONS[c] in q['prompt'] for q in pair)
    records=[];archives={}
    for p in HERE.glob('shard*/*.json'):
        if p.stem in ('runtime','progress','complete','pilot_complete'):continue
        d=json.loads(p.read_text());meta=next(r for r in rows if r['id']==d['id'])
        assert d['category']==meta['category'] and d['source']==meta['source'] and d['fold']==meta['fold']
        assert set(d['answers'])=={q['id'] for q in bank(d['category'])}
        for q in bank(d['category']):
            z=d['answers'][q['id']]
            assert len(z['logits'])==len(q['labels'])==len(z['full'])
            assert np.isfinite(z['logits']).all() and (np.array(z['full'])>=0).all() and sum(z['full'])<=1.00001
        vec=Path(d['vector'])
        if vec.exists():assert sha(vec)==d['vector_sha256']
        f=load_vectors(d,archives)
        assert all(f[k].shape==(2048,) for k in ('entrance','spread','middle','final','final_content'))
        assert all(np.isfinite(v).all() for v in f.values())
        records.append(p.stem)
    report=dict(manifest_passed=True,unique_audio=1000,unique_captions=1000,raw_sources=len(sources),
          records_verified=len(records),expected_records=3000,complete=len(records)==3000,
          manifest_sha256=sha(HERE/'manifest.json'),
          analysis_sha256=sha(HERE/'analyze.py'),audit_sha256=sha(__file__))
    write(HERE/'audit.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
