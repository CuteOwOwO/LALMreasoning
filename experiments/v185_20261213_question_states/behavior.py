"""Exploratory check. Does the ordering of the two species actually reverse?"""
from extract import extract,np,ROOT,write_once
from analysis import components
ids,h,y,_=extract()
d=components(h)
z=h[6:].mean(axis=4).reshape(3,2,4,2,4,2,3,2,2048)
result={}
for L,layer in enumerate([12,24,32]):
    text=(d[:6:2]-d[1:6:2])*.5
    ref=text[:,::-1,: ,L,1]
    ref=(ref.sum(2,keepdims=True)-ref)/3
    ref=ref/np.linalg.norm(ref,axis=-1,keepdims=True)
    a=z[...,L,1,:]
    v=(a*ref[:,None,None,:,:,None,:]).sum(-1)
    dif=v[:,0,:,None]-v[:,1,None,:]
    assert dif.shape==(3,4,4,2,4,2)
    reg=dif[...,0]
    sw=dif[...,1]
    row=dict(n=reg.size,regular=int((reg>0).sum()),swapped=int((sw<0).sum()),
             difference=int((reg>sw).sum()),both=int(((reg>0)&(sw<0)).sum()),
             stays_regular=int(((reg>0)&(sw>0)).sum()),stays_reversed=int(((reg<0)&(sw<0)).sum()),
             means=[float(reg.mean()),float(sw.mean())],
             by_format=[int(((reg[:,:,:,w]>0)&(sw[:,:,:,w]<0)).sum()) for w in [0,1]])
    # Positive margins mean preference for the newly assigned word.
    m=y[6:,:,:,1,:,:,0,0].mean((-2,-1)).reshape(3,2,4,2,4)
    lead=m[:,0,:,None]+m[:,1,None,:]
    row['swap_behavior']=[]
    for w in [0,1]:
        rev=sw[:,:,:,w]<0
        pos=lead[:,:,:,w]>0
        by_pair=[]
        for p in range(3):
            by_pair.append(dict(flips=int(rev[p].sum()),behavior=int(pos[p].sum()),matched=int((pos[p]==rev[p]).sum())))
        row['swap_behavior'].append(dict(flip_pos=int((rev & pos).sum()),flip_neg=int((rev & ~pos).sum()),
            noflip_pos=int((~rev & pos).sum()),noflip_neg=int((~rev & ~pos).sum()),by_pair=by_pair))
    result[layer]=row
    print(layer,row['swap_behavior'])
assert result[32]['difference']==380
write_once(ROOT/'behavior.json',result)
