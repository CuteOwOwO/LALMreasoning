"""Second scoring pass. Read assignments and answer positions from text only."""
import re
import numpy as np
from build import ROOT,json,sha
from statistics import mean
from collections import defaultdict

def main():
    data=json.loads((ROOT/'recordings.json').read_bytes())
    summary=json.loads((ROOT/'summary.json').read_bytes())
    blocks=json.loads((ROOT/'manifest.json').read_bytes())
    files=sorted((ROOT/'omni').glob('*.json'))
    assert len(files)==len(blocks)==len(data['hashes'])==163
    scores=defaultdict(dict)
    for file,b in zip(files,blocks,strict=True):
        assert int(file.stem)==b['id'] and sha(file)==data['hashes'][file.name]
        if b['mode']!='sound':
            continue
        animal=b['clips'][0]['category']
        for j,y in zip(b['rows'],json.loads(file.read_bytes())['rows'],strict=True):
            p=j['prompt']
            if 'unspecified' in p or 'Which animal made' in p:
                continue
            lines=[s for s in p.splitlines() if re.search(r'\b'+animal+r'\b',s)]
            assert len(lines)==1
            answer=lines[0].rstrip('.').split()[-1]
            label=re.search(r'([AB]): '+answer+r'\.',p).group(1)
            assert y['audio']==125
            kind='A' if 'for a baby' in p else 'B' if 'word names' in p else 'C'
            for head in ('fp','bf'):
                l,r=y[head]
                scores[head].setdefault((b['id'],kind),[]).append(l-r if label=='A' else r-l)
    for head,items in scores.items():
        rec=[r for r in data[head] if r['mode']=='sound']
        assert len(items)==3*len(rec)==462
        for r in rec:
            for k in 'ABC':
                a=items[r['block'],k]
                assert len(a)==8 and abs(mean(a)-r[k+'S'])<1e-8
        yy=np.array([[r['AS'],r['BS']] for r in rec])
        g=np.array([r['animal'] for r in rec])
        dummy=(g[:,None]==np.unique(g)).astype(float)
        for key in ('primary','residual'):
            x=dummy
            if key=='residual':
                x=np.column_stack([x,[[r[k] for k in ('old_rec','R0','CS')] for r in rec]])
            y=yy-x@np.linalg.pinv(x)@yy
            val=np.corrcoef(y.T)[0,1]
            assert abs(val-summary[head][key]['r'])<1e-8
            print(head,key,val)
    print('All hashes, prompt-based margins and correlations verified.')

if __name__=='__main__':
    main()
