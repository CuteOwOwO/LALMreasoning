"""Native inputs only. Checkpoint each point; never replace completed records."""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import numpy as np
import torch
from common import *

V71=next((ROOT/'experiments').glob('v071_*'))
sys.path.insert(0,str(V71))
from inference import Model

def named(text):
    if re.search(r'\b(?:not|unknown|unsure|unclear|cannot|unable)\b',text,re.I):return []
    return [key for key,_,pat in CONCEPTS if re.search(r'\b(?:'+pat+r')\b',text,re.I)]

class Atlas(Model):
    @torch.inference_mode()
    def vectors(self,prefix):
        e,p,m=prefix
        assert m.any()
        inp=e[m].float()
        out=self.net.model(inputs_embeds=e[None],position_ids=p[:,None,:],
                 use_cache=False,output_hidden_states=True)
        hs=out.hidden_states
        return dict(entrance=inp.mean(0).cpu().numpy(),spread=inp.std(0,unbiased=False).cpu().numpy(),
             middle=hs[len(hs)//2][0,-1].float().cpu().numpy(),
             final=hs[-1][0,-1].float().cpu().numpy(),
             final_content=hs[-1][0,m].float().mean(0).cpu().numpy(),
             tokens=np.array([int(m.sum()),len(e)],dtype=np.int64))

    @torch.inference_mode()
    def score_many(self,items,include_free=True):
        # items: key, category, (native embeddings, native positions)
        result={k:dict(category=c,answers={}) for k,c,_ in items}
        if include_free:
            for i in range(0,len(items),4):
                chunk=items[i:i+4]
                texts=self.free([p for _,_,p in chunk],FREE)
                for (k,_,_),text in zip(chunk,texts):
                    result[k].update(free=text,named=named(text))
        jobs=[(k,q,p) for k,c,p in items for q in bank(c)]
        for i in range(0,len(jobs),8):
            chunk=jobs[i:i+8]
            vals=self.choices([p for _,_,p in chunk],[q for _,q,_ in chunk])
            for (k,q,_),v in zip(chunk,vals):result[k]['answers'][q['id']]=v
        return result

def ensure_gpu_idle():
    physical=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert physical.isdigit(),'Set exactly one physical GPU'
    info=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    uuid,mem,util=[x.strip() for x in info.split(',')]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
    assert int(mem)<1000 and int(util)<10 and not any(line.startswith(uuid) for line in apps.splitlines()),(info,apps)
    return dict(gpu=physical,info=info,apps=apps)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=3)
    ap.add_argument('--limit',type=int);ap.add_argument('--controls',action='store_true');args=ap.parse_args()
    rows=json.loads((HERE/'manifest.json').read_text());assert len(rows)==1000
    outdir=HERE/('controls' if args.controls else f'shard{args.shard}')
    if (outdir/'complete.json').exists(): print('Already complete',outdir,flush=True);return
    resource=ensure_gpu_idle()
    outdir.mkdir(exist_ok=True)
    torch.manual_seed(SEED);np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=Atlas()
    runtime=dict(seed=SEED,revision=REVISION,host=socket.gethostname(),torch=torch.__version__,
       transformers=__import__('transformers').__version__,dtype=str(next(model.net.parameters()).dtype),
       hidden_size=model.net.config.text_config.hidden_size if hasattr(model.net.config,'text_config') else model.net.config.hidden_size,
       argv=sys.argv,resource_before_load=resource,started=time.time(),
       hashes={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'manifest.json',HERE/'tasks.json',HERE/'README.md',HERE/'MATH.md',*sorted(HERE.glob('*.py')),V71/'inference.py',next((ROOT/'experiments').glob('v064_*'))/'engine.py']})
    write(outdir/'runtime.json',runtime)
    if args.controls:
        controls=[]
        for key in KEYS:
            for j,t in enumerate(['The event is {}.','This represents {}.','The source is {}.','The example depicts {}.']):
                ident=f'named_{key}_{j}'
                if (outdir/(ident+'.json')).exists():continue
                e,p,_=model.prefix(dict(phrase=t.format(DESCRIPTIONS[key])),'text')
                controls.append((ident,key,(e,p)))
        for i in range(0,len(controls),8):
            val=model.score_many(controls[i:i+8])
            for key,result in val.items():write(outdir/(key+'.json'),result)
            print('controls',min(i+8,len(controls)),'/',len(controls),flush=True)
        # Blank and 5-second silence for every category; exact-duration TTS silence
        # for the first test-fold sample per category (diagnostic, not all 1000).
        import librosa
        for key in KEYS:
            r=next(r for r in rows if r['category']==key and r['fold']==5)
            jobs=[]
            for mode in ('blank','silence','tts_silence'):
                ident=f'{mode}_{key}'
                if (outdir/(ident+'.json')).exists():continue
                if mode=='blank':e,p,_=model.prefix(dict(phrase=''),'text')
                elif mode=='silence':e,p,_=model.prefix({},'silence')
                else:
                    from engine import START,END,AUDIO,Captured
                    wav=librosa.load(r['paths']['tts'],sr=16000)[0]
                    inp=model.proc(text=START+AUDIO+END,audio=[np.zeros_like(wav)],sampling_rate=16000,return_tensors='pt').to('cuda')
                    got={}
                    def capture(module,a,kw):
                        got.update(e=kw['inputs_embeds'][0],p=kw['position_ids'][:,0,:]);raise Captured
                    handle=model.net.model.register_forward_pre_hook(capture,with_kwargs=True)
                    try:model.net(**inp,use_cache=False)
                    except Captured:pass
                    finally:handle.remove()
                    e,p=got['e'],got['p']
                jobs.append((ident,key,(e,p)))
            for ident,result in model.score_many(jobs).items():write(outdir/(ident+'.json'),result)
        write(outdir/'complete.json',dict(n=175,ended=time.time()))
        return
    selected=[r for i,r in enumerate(rows) if i%args.shards==args.shard]
    if args.limit is not None:selected=selected[:args.limit]
    vdir=ASSETS/f'vectors{args.shard}';vdir.mkdir(parents=True,exist_ok=True)
    jobs=[(r,m) for r in selected for m in MODES]
    done=0;t0=time.time()
    for i in range(0,len(jobs),4):
        batch=jobs[i:i+4]; points=[];details={}
        for r,mode in batch:
            ident=r['id']+'_'+mode
            if (outdir/(ident+'.json')).exists():
                done+=1;continue
            e,p,mask=model.prefix(r,mode)
            f=model.vectors((e,p,mask))
            vec=vdir/(ident+'.npz');assert not vec.exists(),f'Orphan vector: {vec}'
            np.savez_compressed(vec,**f)
            points.append((ident,r['category'],(e,p)))
            details[ident]=dict(id=r['id'],mode=mode,fold=r['fold'],source=r['source'],vector=str(vec),
                 vector_sha256=sha(vec),tokens=f['tokens'].tolist())
        for ident,result in model.score_many(points).items():
            result.update(details[ident]);write(outdir/(ident+'.json'),result);done+=1
        write(outdir/'progress.json',dict(done=done,total=len(jobs),elapsed=time.time()-t0,updated=time.time()))
        print(f'shard {args.shard}: {done}/{len(jobs)} elapsed {time.time()-t0:.1f}s',flush=True)
    write(outdir/('pilot_complete.json' if args.limit is not None else 'complete.json'),dict(n=done,ended=time.time()))

if __name__=='__main__':main()
