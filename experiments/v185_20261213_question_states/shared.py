"""Post hoc. Use the same signed text axis across BOTH formats and all questions."""
from extract import extract,np,ROOT,write_once
from analysis import components
ids,h,y,_=extract()
d=components(h)
results={}
for L,layer in enumerate([12,24,32]):
    # reference is based entirely on text
    t=(d[:6:2]-d[1:6:2])[:,:,:,L,1]
    a=h[6:].mean(axis=4)[...,L,1,:].reshape(3,2,4,2,4,2,2048)
    results[layer]={}
    for label,ax in [('simple',t[:,0].mean(1)),('called',t[:,1].mean(1)),('both',t.mean((1,2))),
                     ('both_no_q',(t.sum((1,2))[:,None]-t.sum(1))/6)]:
        ax=ax/np.linalg.norm(ax,axis=-1,keepdims=True)
        if ax.ndim==2:ax=ax[:,None,:]
        v=(a*ax[:,None,None,None,:,None,:]).sum(-1)
        dif=v[:,0,:,None]-v[:,1,None,:]
        rows=[]
        for w in range(2):
            reg,sw=dif[:,:,:,w,:,0],dif[:,:,:,w,:,1]
            rows.append(dict(normal=int((reg>0).sum()),moves=int((reg>sw).sum()),both=int(((reg>0)&(sw<0)).sum()),
                       by_species_pair=((reg>0)&(sw<0)).sum((1,2,3)).tolist(),
                       by_question=((reg>0)&(sw<0)).sum((0,1,2)).tolist(),
                       regular_mean=float(reg.mean()),swap_mean=float(sw.mean())))
        if layer==32:print(label,rows)
        results[layer][label]=rows
write_once(ROOT/'shared.json',results)
