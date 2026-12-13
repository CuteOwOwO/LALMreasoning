"""Independent projection/ranking check using a direct loop over recordings and contrast cells."""
from extract import read,np,ROOT,write_once
from itertools import combinations
from statistics import mean
def main():
    scores=read(ROOT/'scores.json')
    ref=read(ROOT/'summary.json')
    delta={}
    checks={}
    vectors={}
    for b in read(ROOT/'manifest.json'):
        file=ROOT/'omni'/f"{b['id']:03}.npz"
        values=np.load(file)['h']
        # Restore via halfwords, independently of extract.py bit shifts
        a=np.zeros((*values.shape,2),dtype=np.int16)
        a[...,1]=values
        vec=a.view('<f4')[...,0].astype(float)
        for j,h in zip(b['rows'],vec):
            if j['flip']:continue
            i=b['pair']*2+j['target'] if not b['clips'] else scores['ids'].index(b['clips'][0]['source'])
            w=j['style']//4
            v=(i,w,j['q'])
            delta[v]=delta.get(v,0)+(.5 if j['switch']==0 else -.5)*h[:,1]
            vectors[i,w,j['switch'],j['order'],j['q']]=h[:,0]
    for label,idx in [('text',range(6)),('sound',range(6,30))]:
        vals=[]
        for (i,w,s,o,q),v in vectors.items():
            if i in idx and q:
                orig=vectors[i,w,s,o,0]
                vals.append(np.linalg.norm(v-orig,axis=1)/np.linalg.norm(orig,axis=1))
        checks[label]=dict(max_norm_ratio=np.max(vals,axis=0).tolist(),n_changed=int((np.max(vals,axis=1)>0).sum()),n=len(vals))
    resp=np.zeros((24,2,4))
    for (i,w,q),v in delta.items():
        if i<6:continue
        animal=(i-6)//4
        axis=sum(delta[animal,1-w,t]-delta[animal^1,1-w,t] for t in range(4) if t!=q)
        resp[i-6,w,q]=axis[1]@v[1]/np.linalg.norm(axis[1])
    assert np.allclose(resp,np.array(scores['features']['projection'])[:,:,:,1,1])
    y=np.array(scores['fp']['S'])[6:]
    def orders(x,i,w,j,k):
        d=x[:,w,j]-x[:,w,k]
        others=[l for l in range(24) if i!=l and l//4==i//4]
        return d[i]-mean(d[others])
    out=[]
    for i in range(24):
        for w in range(2):
            for j,k in combinations(range(4),2):
                r=orders(resp,i,w,j,k)
                t=orders(y,i,w,j,k)
                out.append(.5 if min(abs(r),abs(t))<1e-10 else float(r*t>0))
    assert abs(mean(out)-ref['fp']['comparison']['projection_24_post']['S']['within']['concordance'])<1e-9
    checks['main']={'successes':sum(out),'n':len(out)}
    print(checks)
    write_once(ROOT/'verify.json',checks)

if __name__=='__main__':main()
