"""Describe geographically distinct dog inputs, without using downstream task labels."""
import numpy as np
from analyze import load, point
from design import HERE,MODES,write


def main():
    meta,data,entry,anchor,_=load()
    test=[i for i,r in enumerate(meta) if r['fold']>=4]
    dog=[i for i in test if meta[i]['animal']=='dog']
    result={}
    for name,reps in [('entry',entry),('anchor',anchor)]:
        def unit(i,m):
            x=reps[i,m].astype(float)
            return x/np.linalg.norm(x)
        def distance(i,m,j,n):
            return float(1-unit(i,m)@unit(j,n))
        routes={}
        for m in MODES:
            recognized=[i for i in dog if point(data[i,m],'dog')[1]]
            rivals=[j for j in test if meta[j]['animal']!='dog']
            examples=[]
            for i in recognized:
                by_mode={n:distance(i,m,i,n) for n in MODES}
                near=min(distance(i,m,j,m) for j in rivals)
                examples.append(dict(id=meta[i]['id'],paired=by_mode,nearest_wrong_in_source=near))
            routes[m]=dict(n=len(recognized),examples=examples,
                           mean_distance_to_dog_text=float(np.mean([x['paired']['text'] for x in examples])) if examples else None,
                           n_other_animal_closer_than_dog_text=sum(x['nearest_wrong_in_source']<x['paired']['text']-1e-10 for x in examples))
        result[name]=routes
    result['recognized_routes_per_group']={meta[i]['id']:[m for m in MODES if point(data[i,m],'dog')[1]] for i in dog}
    write(HERE/'dog_audit.json',result)
if __name__=='__main__':main()
