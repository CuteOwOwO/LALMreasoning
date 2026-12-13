"""Exploratory, after inspecting the three layers. No new model calls."""
from extract import ROOT,read,write_once,np,NAMES
s=read(ROOT/'scores.json')
b=np.asarray(s['fp']['both'])[6:]
err=np.asarray(s['fp']['swap_rate'])[6:]
vals={}
for l,layer in enumerate([12,24,32]):
    x=np.array(s['features']['projection'])[...,l,:]
    cos=np.array(s['features']['cosine'])[...,l,:]
    vals[layer]=dict(pre=int((x[...,0]>0).sum()),post=int((x[...,1]>0).sum()),
        cosine_pre=float(cos[...,0].mean()),cosine_post=float(cos[...,1].mean()),
        by_format=cos[...,1].mean((0,2)).tolist())
print(vals)
x=x[...,1]
def counts(mask):
    return [int(((x>0)&mask).sum()),int(mask.sum())]
diag={'by_layer':vals,'per_species':{name:counts(np.broadcast_to((np.arange(24)//4==i)[:,None,None],x.shape)) for i,name in enumerate(NAMES)},
    'by_swap_hits':{k:counts(err==k/4) for k in range(5)},
    'by_joint_hits':{k:counts(b==k/4) for k in range(5)}}
z=x.reshape(3,2,4,2,4)
# Both targets, arbitrary combination of two recordings, matched format/question.
gaps=z[:,0,:,None]+z[:,1,None,:]
diag['target_pair']=[int((gaps>0).sum()),gaps.size]
diag['cosine_by_hits']={k:float(cos[...,1][err==k/4].mean()) for k in range(5)}
diag['zero_swap_by_format']=[counts((err==0)&(np.arange(2)[None,:,None]==w)) for w in range(2)]
diag['by_format_q']=[]
for w in range(2):
    for q in range(4):
        diag['by_format_q'].append(dict(w=w,q=q,cosine=float(cos[:,w,q,1].mean()),
            correct_text=round(24*np.array(s['fp']['both'])[:6,w,q].mean()),correct_sound=round(96*b[:,w,q].mean())))
print(diag)
write_once(ROOT/'followup.json',diag)
