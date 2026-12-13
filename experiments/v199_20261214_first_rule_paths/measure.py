import argparse
import os
import platform
import sys
import time
from build import ROOT, OLD, SEED, build, sha, json, save, QUESTION, LAYERS
import numpy as np
import torch
import transformers
import librosa

V84 = next(ROOT.parent.glob('v084_*'))
sys.path.insert(0, str(V84))
from run import Runner, ensure_gpu_idle, MODEL, REVISION, SUFFIX, waveform
from cached_worker import ExtractorCache

class Inference:
    def __init__(self):
        self.runner = Runner()
        self.net = self.runner.net
        self.tokenizer = self.runner.proc.tokenizer
        self.tokenizer.padding_side = 'right'
        self.weight = self.net.lm_head.weight.float()
        assert self.net.lm_head.bias is None
        self.labels = [self.tokenizer.encode(SUFFIX+x)[-1] for x in 'AB']
        assert self.labels == [32,33]
        self.cache = ExtractorCache(self.runner.proc.feature_extractor)
        self.runner.proc.feature_extractor = self.cache
        self.devices = next(self.net.parameters()).device

    def prepare(self, block):
        self.cache.entries.clear()
        self.waves = [waveform(c['path'], c['sha']) for c in block['clips']]
        if block['mode']=='mute':
            self.waves = [self.waves[0]*0.]
        self.audio, self.length = None, None
        if self.waves:
            proc = self.runner.proc(text=block['rows'][0]['prompt']+SUFFIX,audio=self.waves,sampling_rate=16000,return_tensors='pt').to('cuda')
            lm = proc.feature_attention_mask
            self.length = lm.sum(dim=-1)
            self.audio = self.net.get_audio_features(proc.input_features,feature_attention_mask=lm,audio_feature_lengths=None)
            assert self.audio.shape == (125,2048)

    def encode(self, rows):
        prompts = [r['prompt']+SUFFIX for r in rows]
        if self.audio is not None:
            prompts = [p.replace('<|AUDIO|>', '<|AUDIO|>'*len(self.audio)) for p in prompts]
        tokens = self.tokenizer(prompts,padding=True,return_tensors='pt').to('cuda')
        ids, mask = tokens.input_ids,tokens.attention_mask
        emb = self.net.get_input_embeddings()(ids)
        audio_mask = ids == self.net.config.audio_token_index
        n = len(rows)
        if self.audio is not None:
            assert torch.all(audio_mask.sum(1)==len(self.audio))
            emb[audio_mask] = self.audio.repeat(n,1).to(emb.dtype)
        else:
            assert not audio_mask.any()
        pos, _ = self.net.get_rope_index(ids, attention_mask=mask, audio_seqlens=None if self.length is None else self.length.repeat(n))
        last = mask.sum(1)-1
        assert torch.all(ids[torch.arange(n,device='cuda'),last]==self.tokenizer.encode(SUFFIX)[-1])
        return ids,mask,emb,pos,last

    def score(self, emb, mask, pos, last, custom=None):
        n=emb.shape[0]
        y=self.net.model(inputs_embeds=emb,position_ids=pos,attention_mask=mask if custom is None else custom,use_cache=False).last_hidden_state
        y=y[torch.arange(n,device='cuda'),last]
        bf=self.net.lm_head(y).float()
        fp=y.float()@self.weight.T
        return [dict(fp=z,top=t) for z,t in zip(fp[:,self.labels].tolist(),fp.argmax(-1).tolist())]

    def patch(self, block):
        self.prepare(block)
        ids,mask,emb,pos,last=self.encode(block['rows'])
        idx=torch.arange(len(ids),device=ids.device)
        suffix=[r['prompt'].split(QUESTION+'\n')[1] for r in block['rows']]
        tails=[self.tokenizer.encode(s+SUFFIX) for s in suffix]
        question=self.tokenizer.encode(QUESTION+'\n')
        post=last-torch.tensor([len(t) for t in tails],device=ids.device)
        assert (ids[idx,post]==question[-1]).all()
        for i,end in enumerate(post.tolist()):
            assert ids[i,end-len(question)+1:end+1].tolist()==question
            assert ids[i,end+1:int(last[i])+1].tolist()==tails[i]
        query=post[:,None]+torch.arange(1-len(question),1,device=ids.device)[None,:]
        rules=[]
        for r in block['rows']:
            lines=r['prompt'].splitlines()
            first=[line for line in lines if line.startswith('If the event is ')]
            second=[line for line in lines if line.startswith('If you trade ')]
            openers=[line for line in lines if line.startswith('You are playing a trading game.')]
            assert len(first)==2 and len(second)==2 and len(openers)==1
            rules.append((first,second,openers[0]))
        ids_cpu=ids.tolist()
        starts=[]
        for i,(first,second,opener) in enumerate(rules):
            def locate(part):
                tok=self.tokenizer.encode(part)
                hits=[j for j in range(len(ids_cpu[i])-len(tok)+1) if ids_cpu[i][j:j+len(tok)]==tok]
                assert len(hits)==1,(part,hits)
                return hits[0],len(tok)
            fa,fl=locate('\n'.join(first)+'\n')
            sa,sl=locate('\n'.join(second)+'\n')
            oa,ol=locate(opener+'\n')
            assert oa+ol==fa and fa+fl==sa and sa+sl<int(query[i,0])
            assert ol>=len(question) and int(query[i,-1])==int(post[i])
            starts.append(dict(first=(fa,fl),second=(sa,sl),opening=(oa,len(question)),
                               question=(int(query[i,0]),len(question))))
        seq=ids.shape[1]
        row=torch.arange(seq,device=ids.device)
        cause=(row[:,None]>=row[None,:])[None,None].expand(len(ids),1,-1,-1)
        base=(cause & mask[:,None,None,:].bool()).clone()
        # A fully masked padded query is never scored; real positions retain a self edge.
        minus=torch.finfo(emb.dtype).min
        def convert(good):
            return {k:torch.zeros(good.shape,device=ids.device,dtype=emb.dtype).masked_fill(~good,minus)
                    for k in {l.attention_type for l in self.net.model.layers}}
        clean=self.score(emb,mask,pos,last)
        local=self.score(emb,mask,pos,last,convert(base))
        error=max(abs(x-y) for a,b in zip(clean,local) for x,y in zip(a['fp'],b['fp']))
        match=sum(a['top']==b['top'] for a,b in zip(clean,local))
        assert error<=.25 and match>=15,(block['id'],error,match)
        out=dict(clean=clean,mask_clean=local,arms={},check=dict(error=error,match=match,spans=starts))
        names=['direct','to_second','to_target','to_question','to_target_question',
               'all_later','direct_question','direct_target_question','second_to_target_question','opening']
        for name in names:
            allowed=base.clone()
            for i,start in enumerate(starts):
                lo,n=start['first']
                sa,sl=start['second']
                qa,ql=start['question']
                after=int(last[i])+1
                lo_src,n_src=lo,n
                intervals={
                    'direct':[(qa+ql,after)],
                    'to_second':[(sa,sa+sl)],
                    'to_target':[(sa+sl,qa)],
                    'to_question':[(qa,qa+ql)],
                    'to_target_question':[(sa+sl,qa+ql)],
                    'all_later':[(sa,after)],
                    'direct_question':[(qa,after)],
                    'direct_target_question':[(sa+sl,after)],
                    'second_to_target_question':[(sa+sl,qa+ql)],
                    'opening':[(sa,after)],
                }[name]
                if name=='second_to_target_question':
                    lo_src,n_src=sa,sl
                if name=='opening':
                    lo_src=lo-n
                    assert lo_src>=0
                for lower,upper in intervals:
                    assert upper>lower>=lo_src+n_src
                    allowed[i,0,lower:upper,lo_src:lo_src+n_src]=False
            out['arms'][name]=self.score(emb,mask,pos,last,convert(allowed))
        return out


@torch.inference_mode()
def main():
    start=time.monotonic()
    blocks=build()
    manifest=sha(ROOT/'manifest.json')
    assert blocks==json.loads((ROOT/'manifest.json').read_bytes())
    assert manifest=='50d375b0a0bfc5aba815eec68bcd95acdb7c30b6fd4814e0d50032497b7aa80d'
    for b in blocks:
        for c in b['clips']: assert sha(c['path'])==c['sha']
    weights={p.name:sha(p) for p in MODEL.glob('*.safetensors')}
    p=json.loads((OLD/'runtime_smoke.json').read_bytes())
    assert weights==p['weights'] and REVISION==p['revision']
    check=ensure_gpu_idle()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m=Inference()
    out=ROOT/'omni'
    out.mkdir()
    scripts=[ROOT/name for name in ('PLAN.md','build.py','measure.py')]+[V84/'run.py',V84/'cached_worker.py',next(ROOT.parent.glob('v064_*/engine.py'))]
    save('runtime.json',dict(host=platform.node(),gpu=check,manifest=manifest,weights=weights,revision=REVISION,
        seed=SEED,torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),
        scripts={str(p.relative_to(ROOT.parent)):sha(p) for p in scripts},layers=LAYERS,batch=16))
    for b in blocks:
        save(f'omni/{b["id"]:03}.json',m.patch(b))
        print(b['id'],b['mode'],round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    main()
