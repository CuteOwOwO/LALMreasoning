"""Build the preregistered basis once, so every shard uses identical coordinates."""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from sklearn.linear_model import Ridge
from tokenizers import Tokenizer
from run import HERE,V64,ASSETS,ANIMALS,REF,HOLD,sha,write


def main():
    model=ASSETS/'model'
    wm=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    key='thinker.model.embed_tokens.weight'
    tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'))
    ids=lambda ws:sorted({i for w in ws for i in tokenizer.encode(' '+w,add_special_tokens=False).ids})
    with safe_open(str(model/wm[key]),framework='pt',device='cpu') as f:
        v=f.get_slice(key)
        get=lambda ws:np.stack([v[i:i+1].float().numpy()[0] for i in ids(ws)]).astype(float)
        refs,hold=get(REF),get(HOLD)
    x=[];y=[];hashes={}
    for i,r in enumerate(json.loads((V64/'manifest.json').read_text())):
        if r['fold']>2:continue
        file=V64/f'shard{i%3}'/(r['id']+'_sound.npz')
        hashes[r['id']]=sha(file)
        x.append(np.load(file)['entry'].astype(float))
        y.append(np.eye(4)[ANIMALS.index(r['animal'])])
    x=np.stack(x)
    W=Ridge(alpha=1.,solver='svd').fit(x,np.stack(y)).coef_
    U,s,_=np.linalg.svd(np.vstack((W,refs)).T,full_matrices=False)
    S=U[:,s>s[0]*1e-9]
    x-=x.mean(0)
    _,s,vt=np.linalg.svd(x-(x@S)@S.T,full_matrices=False)
    P=vt[:4].T
    assert np.abs(P.T@S).max()<1e-7
    target=HERE/'frozen_basis.npz'
    with target.open('xb') as file:np.savez(file,P=P,W=W,refs=refs,hold=hold,singular=s[:4],rank=S.shape[1])
    write(HERE/'basis_manifest.json',dict(hash=sha(target),sources=hashes,reference_ids=ids(REF),held_ids=ids(HOLD),
                                         seed=641210,rank=S.shape[1],singular=s[:4].tolist()))
if __name__=='__main__':main()
