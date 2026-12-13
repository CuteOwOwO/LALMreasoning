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
    result[layer]=row
    print(layer,row)
assert result[32]['difference']==380
write_once(ROOT/'reversal.json',result)
