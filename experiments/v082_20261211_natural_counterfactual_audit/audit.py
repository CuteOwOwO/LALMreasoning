import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;V81=next(HERE.parent.glob('v081_*'));sys.path.insert(0,str(V81))
from common import bank,MODES,sha,write

def main():
    meta={r['id']:r for r in json.loads((V81/'manifest.json').read_text())};records=[]
    for p in HERE.glob('shard*/*.json'):
        if p.stem in ('runtime','controls','progress','complete'):continue
        r=json.loads(p.read_text());a,b=meta[r['id']],meta[r['other_id']]
        assert a['fold']==b['fold']==5 and a['id'][-2:]==b['id'][-2:]
        assert bank(a['category'])[0]['order'][1]==b['category']
        assert a['source']==r['source'] and b['source']==r['other_source']
        for kind,actual in [('original',a),('swapped',b)]:
            d=r['raw'][kind];assert d['query_category']==a['category'] and d['category']==actual['category']
            assert set(d['answers'])=={q['id'] for q in bank(a['category'])}
            for q in bank(a['category']):
                v=d['answers'][q['id']]
                assert len(v['logits'])==len(v['full'])==len(q['labels'])
                assert np.isfinite(v['logits']).all() and np.isfinite(v['full']).all()
                assert min(v['full'])>=0 and sum(v['full'])<=1.00001
        records.append(p.stem)
    assert len(records)==600 and len(set(records))==600
    controls={};max_diff=0.;same_decisions=True;runtimes=[]
    for s in range(3):
        assert json.loads((HERE/f'shard{s}'/'complete.json').read_text())['n'] in (198,201)
        rt=json.loads((HERE/f'shard{s}'/'runtime.json').read_text());assert rt['decoder_dtype']=='torch.float32'
        runtimes.append(dict(host=rt['host'],gpu=rt['gpu'],revision=rt['revision'],torch=rt['torch']))
        for k,d in json.loads((HERE/f'shard{s}'/'controls.json').read_text()).items():
            if k in controls:
                for q in d['answers']:
                    a=np.array(controls[k]['answers'][q]['logits']);b=np.array(d['answers'][q]['logits'])
                    max_diff=max(max_diff,float(abs(a-b).max()));same_decisions=bool(same_decisions and a.argmax()==b.argmax())
            else:controls[k]=d
    assert same_decisions
    write(HERE/'audit.json',dict(complete=True,records=600,input_query_combinations=1200,
        controls_across_hosts_same_decisions=same_decisions,max_control_logit_diff=max_diff,
        runtime=runtimes,summary_sha256=sha(HERE/'summary.json'),script_sha256=sha(__file__)))
    print(json.dumps(json.loads((HERE/'audit.json').read_text()),indent=2))

if __name__=='__main__':main()
