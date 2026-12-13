"""Compare text task contrasts to audio, without fitting to behavior."""
from extract import extract,ROOT,write_once,NAMES,np
from build import SEED
from itertools import combinations

def components(h):
    # h: sample, rule, question, assignment, order, layer, position, width
    d=(h[:,:,:,0]-h[:,:,:,1]).mean(axis=3)
    return d

def projection(d,same=False,allq=False):
    text=(d[:6:2]-d[1:6:2])*.5
    # text direction taken only after question, shared for pre/post
    ref=text[...,1,:]
    if not same:ref=ref[:,::-1]
    ref=ref.mean(2,keepdims=True)+np.zeros_like(ref) if allq else (ref.sum(2,keepdims=True)-ref)/3
    ref=ref/np.linalg.norm(ref,axis=-1,keepdims=True)
    ref=np.repeat(ref,8,axis=0)*np.repeat([1.,-1.]*3,4)[:,None,None,None,None]
    proj=(d[6:]*ref[...,None,:]).sum(-1)
    cos=proj/np.linalg.norm(d[6:],axis=-1)
    return proj,cos

def batch_scores(y,idx):
    z=y[...,idx,:]
    margin=z[...,0]
    hit=z[...,1]
    return dict(S=margin.mean(axis=(3,4,5)),swap=margin[:,:,:,1].mean((3,4)),
                both=hit.prod(axis=3).mean((3,4)),usual_rate=hit[:,:,:,0].mean((3,4)),
                swap_rate=hit[:,:,:,1].mean((3,4)))

def adjust(a,kind):
    if kind=='raw':return a
    x=a.reshape(6,4,2,4)
    group=x.mean(1,keepdims=True)
    if kind=='other':out=x-(group.sum(0,keepdims=True)-group)/5
    elif kind=='within':out=(x-group)*4/3
    else:raise KeyError(kind)
    return out.reshape(a.shape)

def center(a):
    return a-a.mean(axis=-1,keepdims=True)

def corr(x,y):
    a,b=center(x).ravel(),center(y).ravel()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-12 else None

ii,jj=np.triu_indices(4,1)
def order(x):
    delta=x[...,ii]-x[...,jj]
    return np.where(abs(delta)<1e-10,0,np.sign(delta))

def compare(x,y,kind,bootstrap=False):
    a,b=adjust(x,kind),adjust(y,kind)
    u,v=order(a),order(b)
    score=(u*v+1)/2
    row=score.mean((1,2))
    result=dict(r=corr(a,b),concordance=float(row.mean()),ties=int((u*v==0).sum()),
                n=score.size,by_rule=score.mean((0,2)).tolist(),
                by_species=row.reshape(6,4).mean(1).tolist())
    if bootstrap:
        rng=np.random.default_rng(SEED)
        ix=(rng.integers(4,size=(5000,6,4))+4*np.arange(6)[None,:,None]).reshape(5000,24)
        result['ci']=np.quantile(row[ix].mean(1),[.025,.975]).tolist()
        perm=rng.permuted(np.tile(np.arange(24).reshape(1,6,4),(5000,1,1)),axis=2).reshape(5000,24)
        # All adjustments commute with permutations within each species.
        assert np.allclose(adjust(y[perm[0]],kind),b[perm[0]])
        null=((u*v[perm]+1)/2).mean((1,2,3))
        result['p']=(1+int((null>=result['concordance']-1e-10).sum()))/5001
    return result

def main():
    ids,h,y,audit=extract()
    d=components(h)
    signals=projection(d)
    fixed=projection(d,allq=True)[0]
    assert audit['option_bit_changes']==0
    feats={'projection':signals[0],'cosine':signals[1],'same_format':projection(d,same=True)[0],
           'fixed_reference':fixed,'norm':np.linalg.norm(d[6:],axis=-1)}
    result={'audit':audit,'ids':ids,'fp':{},'bf':{},'means':{}}
    measures={}
    for index,key in enumerate(['fp','bf']):
        z=batch_scores(y,index)
        measures[key]=z
        result[key]['behavior']={name:{'text':v[:6].mean(0).tolist(),'sound':v[6:].mean(0).tolist()} for name,v in z.items()}
        result[key]['comparison']={}
        for nm,x in feats.items():
            if key=='bf' and nm!='projection': continue
            for layer,l in enumerate([12,24,32]):
                for pos,p in enumerate(['pre','post']):
                    a=x[...,layer,pos]
                    label=f'{nm}_{l}_{p}'
                    data=result[key]['comparison'][label]={}
                    result['means'][label]=a.mean(0).tolist()
                    for target in ['S','swap','both']:
                        data[target]={adj:compare(a,z[target][6:],adj,bootstrap=(nm=='projection' and l==24 and p=='post'))
                                      for adj in ['raw','other','within']}
    central=result['fp']['comparison']['projection_24_post']['S']
    print(central)
    row=central['within']
    result['gate']=bool(row['concordance']>=.60 and row['ci'][0]>.5 and row['p']<.05)
    print('gate',result['gate'])
    write_once(ROOT/'summary.json',result)
    write_once(ROOT/'scores.json',dict(ids=ids,features={k:v.tolist() for k,v in feats.items()},
        **{k:{t:s.tolist() for t,s in v.items()} for k,v in measures.items()}))

if __name__=='__main__':main()
