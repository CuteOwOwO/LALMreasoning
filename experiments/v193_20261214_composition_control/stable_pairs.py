"""Exploratory same-category comparisons. Select on bank A, evaluate bank B."""
from analyze import ROOT, read, save, SEED, np
from collections import defaultdict
from itertools import combinations

def main():
    data=[r for r in read(ROOT/'recordings.json') if r['mode']=='sound']
    v191=next(ROOT.parent.glob('v191_*'))
    known={r['clip']['source']:all(r['rec']) for r in read(v191/'recordings.json') if r['mode']=='sound'}
    groups=defaultdict(list)
    for row in data:
        clip=row['clips'][0]
        assert known[clip['source']]
        p=np.asarray([row['scores'][f'shared_{b}_{f}_{o}'][0] for b in range(2) for f in range(2) for o in range(2)]).reshape(2,2,2)
        groups[row['category']].append(dict(clip=clip,cohort=row['cohort'],p=p))
    out={}
    for name,quality in [('all',0),('high',.9),('perfect',1)]:
        rows=[]
        for category,examples in groups.items():
            for a,b in combinations(examples,2):
                qa,qb=a['p'],b['p']
                if min(qa[:,:,0].min(),qb[:,:,0].min())<quality:continue
                x,y=(qa[:,:,1]-qb[:,:,1]).mean(1)
                if abs(x)<.125:continue
                if x<0:a,b=b,a
                rows.append(dict(category=category,first=a['clip']['id'],second=b['clip']['id'],
                                 gap_a=abs(x),gap_b=y*np.sign(x),first_p=a['p'].tolist(),second_p=b['p'].tolist()))
        assert rows
        matched=sum(bool(r['gap_b']>0) for r in rows)
        tied=sum(bool(r['gap_b']==0) for r in rows)
        mean=float(np.mean([r['gap_b'] for r in rows]))
        out[name]=dict(n=len(rows),matched=matched,tied=tied,mean=mean,rows=rows)
        print(name,len(rows),matched,tied,mean)
    save('stable_pairs.json',out)
if __name__=='__main__':main()
