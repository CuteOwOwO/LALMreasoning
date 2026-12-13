from analyze import ROOT,PARENT,np,read,save,parent_analysis
from itertools import combinations

def main():
    old={r['clip']['source']:r for r in read(PARENT/'recordings.json') if r['mode']=='sound'}
    records=read(ROOT/'recordings.json')
    result={}
    for label in ['bridge','new','all']:
        rows=[r for r in records if r['mode']=='sound' and (label=='all' or label==r['cohort'])]
        assert len({r['clip']['source'] for r in rows})==len(rows)
        cat=np.array([r['category'] for r in rows])
        m=np.array([r['m'] for r in rows])
        h=np.array([r['p'] for r in rows])
        pairs=np.array([(i,j) for i,j in combinations(range(len(rows)),2) if cat[i]==cat[j]])
        f=parent_analysis.group_center
        corr=parent_analysis.corr
        x=f(m,cat)
        y=f(h,cat)
        def decomp(a):
            direct=a[...,0]
            stack=a[...,1]
            effect=stack-direct
            z=np.sqrt(np.sum(direct**2,axis=0))
            slopes=(direct*stack).sum(0)/np.maximum(z**2,1e-12)
            residual=stack-direct*slopes
            return dict(op_correlation=[corr(direct[:,b],stack[:,b]) for b in range(2)],
               raw_delta_r=corr(effect[:,0],effect[:,1]), slopes=slopes.tolist(),
               adjusted_delta_r=corr(residual[:,0],residual[:,1]),
               direct_r=corr(direct[:,0],direct[:,1]),compose_r=corr(stack[:,0],stack[:,1]))
        d=dict(margin=decomp(x),correctness=decomp(y))
        for name,a in [('margin',x),('correctness',y)]:
            j,k=pairs.T
            z=np.sign(a[j]-a[k])
            compare=(z[:,0]*z[:,1]+1)/2
            d[name]['concordance_op']=compare.mean(0).tolist()
        if label=='bridge':
            a=np.array([old[r['clip']['source']]['margin'] for r in rows]).mean((1,3,4))[:,[0,2]]
            t=m.mean(1)
            d['cross_test']=[corr(f(a,cat)[:,i],f(t,cat)[:,i]) for i in range(2)]
            d['cross_delta']=corr(np.diff(f(a,cat)),np.diff(f(t,cat)))
        result[label]=d
        print(label,d)
    save('detail.json',result)
if __name__=='__main__':main()
